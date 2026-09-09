#!/usr/bin/env python3
"""Geometric Tracker: 매 프레임 tracklet_id 발급 + CLIP 실행 판정(keyframe gate).

SAM은 프레임마다 기억 없이 segment_id를 새로 매긴다. 그래서 시간을 관통하는
이름이 필요하고, 그것이 tracklet_id다. 이 노드가 그 이름을 발급한다.

원칙 — explicit continuity만 처리한다
------------------------------------
직전 프레임과 명백히 이어지는 것만 잇고, 어려운 identity(사라졌다 돌아온
물체가 그때 그 물체인가)는 판단하지 않는다. 판단하지 않는 대신 margin 같은
결함신호를 숫자로 붙여서 DA에 넘긴다.

  Tracker  명백한 것만 잇고, 애매하면 숫자로 표시
  DA       그 숫자를 보고 최종 판정

판별 — 큰 물체는 마스크로, 작은 물체는 3D 거리로
------------------------------------------------
둘 중 하나만 쓰면 정반대로 실패한다(실측):

  거리만    대형 fragmentation 7.00 — 절반만 보이면 centroid가 1m씩 튐
  마스크만  소형 over-seg 626      — 몇 픽셀 흔들려도 IoU가 무너짐

그래서 검출 자기 면적으로 가중해 섞는다:

  fused = w·(1 + IoU) + (1 − w)·cen

+1이 붙는 이유는 대형을 [1,2] 밴드로 올려 greedy가 먼저 확정하게 하려는 것이다.
증거가 확실한 것부터 잠그는 편이 안전하다.

입력에 대하여
-------------
문서는 입력을 masks (N,192,256)로 적지만 wire에는 라벨맵 한 장뿐이다.
Instance3DSet.segment_ids가 어떤 픽셀값이 몇 번 인스턴스인지 알려주므로
(labels == segment_ids[k])로 복원하면 같은 것이 나온다.
"""
from __future__ import annotations

import numpy as np
import rclpy
import torch
from scipy.optimize import linear_sum_assignment

from geometry_msgs.msg import Point, PoseWithCovarianceStamped
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo
from sensor_msgs.msg import Image as ImageMsg

from meridian_msgs.msg import Instance3DSet, Tracklet, TrackletSet

# ---------------------------------------------------------------- 설계 상수
# 문서에서 "확정"으로 표시된 값들. 파라미터로 열어두되 기본값은 정본을 따른다.

VETO_M = 0.3        # d > 0.3m면 화면상 겹쳐 보여도 기각(hard veto)
TAU = 0.05          # admission: fused가 이 값 미만이면 후보 아님
PATIENCE = 5        # 소멸 유예(frame) — FastSAM flicker를 잇는 용도
BIRTH_MIN_AGE = 10  # gate birth 조건 — 노이즈 검출을 걸러내는 생존 요구
BIRTH_GAP = 10      # birth 발화 빈도 상한
COMPACT_EVERY = 30  # 죽은 행 물리 삭제 주기

# w = sigmoid((area − A0) / S).
#
# stretch 시절 실측 p90 = 14,503 · s = 5,000 (a0/s = 2.90, 임계 근접).
# letterbox로 오면서 면적이 줄어드는데, 선형 Jacobian 0.75로 환산하는 방식은
# 실측에서 기각됐다 — letterbox는 면적만 줄이는 게 아니라 종횡비를 보존해
# 소형 검출을 더 살리므로 검출 집합 자체가 바뀐다. 실측 비율은 0.62~0.64다.
#   권고 앵커: A0 = 9,345 · S = 4,096  (a0/s = 2.28)
# 결합 제약 a0/s ≤ ln19 ≈ 2.944 — depth 없는 객체가 iou만으로 매칭될 조건이다.
# a0는 종횡비 의존이라 배포 기하가 바뀌면 다시 재야 한다.
A0 = 9345.0
S = 4096.0

ARENA_INIT = 256    # preallocated 행 수(모자라면 2배로 확장)

# ---------------------------------------------------------------- coverage
COVERAGE_REBIRTH = True   # coverage 발화 시 가시 tracklet에 새 id 재발급
COV_TAU = 0.20      # novelty가 이 값을 넘으면 발화 + anchor 교체
COV_ROWS = 48       # 표집 격자 — 3,072 cell = 전 픽셀의 1%
COV_COLS = 64       # 추정 대상이 비율 scalar 하나라 표집 오차 ±0.7%
COV_BAND = 0.10     # SEEN 판정 상대 band(2m에서 ±20cm · 센서 노이즈 2~4cm)
COV_MIN_INFORMATIVE = 0.10   # 유효 cell 비율이 이보다 낮으면 판정 보류
KF_MIN_GAP = 5      # 발화 최소 간격


def quat_to_rot(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3, dtype=np.float32)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ], dtype=np.float32)


class CoverageGate:
    """새 시점 감지 — 현재 화면이 anchor 시점에 없던 영역을 얼마나 담았나.

    매칭이 잘 될수록 필요해지는 조건이다. 끊기지 않고 계속 매칭되는 물체에는
    embedding을 다시 뜨게 만들 사건이 없어서(birth는 첫 확보 후 재발화하지
    않는다), coverage가 없으면 모든 물체가 첫 포착 시점의 embedding 1장을
    시야에서 사라질 때까지 유지한다. 그 1장이 원거리·사각·부분 가림이었다면
    DA는 평생 그 나쁜 관측으로 판단해야 한다.

    발화 기준이 물체 구성이 아니라 뷰라는 점이 중요하다. 같은 물체들이 그대로
    있어도 뷰가 20% 새로워지면 가시 객체 전체를 재인코딩해서, 물체당 다중
    시점 embedding이 쌓이게 한다(누적·통합은 DA).

    anchor를 발화 시에만 교체하는 이유(ratchet): 직전 프레임과 비교하면
    저속 이동에서 novelty가 매 프레임 리셋되어 영원히 발화하지 않는다.
    고정해 두면 변화가 누적되어 이동 속도와 무관하게 같은 지점에서 발화한다.
    """

    def __init__(self, device: str, tau: float = COV_TAU) -> None:
        self.device = device
        self.tau = tau
        self.anchor_depth: torch.Tensor | None = None   # (H, W) meters
        self.anchor_rot: np.ndarray | None = None       # world_T_anchor
        self.anchor_trans: np.ndarray | None = None
        self.grid: torch.Tensor | None = None           # 표집 인덱스 (2, K)
        self.last_novelty = 0.0
        self.last_informative = 0.0

    # ------------------------------------------------------------------
    def sample_grid(self, h: int, w: int) -> torch.Tensor:
        """48×64 표집 인덱스. 해상도가 같으면 다시 만들지 않는다."""
        if self.grid is not None and self.grid.shape[1] == COV_ROWS * COV_COLS:
            return self.grid
        rr = torch.linspace(0, h - 1, COV_ROWS, device=self.device).round().long()
        cc = torch.linspace(0, w - 1, COV_COLS, device=self.device).round().long()
        gr, gc = torch.meshgrid(rr, cc, indexing="ij")
        self.grid = torch.stack([gr.reshape(-1), gc.reshape(-1)], dim=0)
        return self.grid

    def set_anchor(self, depth: torch.Tensor, rot: np.ndarray,
                   trans: np.ndarray) -> None:
        self.anchor_depth = depth.clone()
        self.anchor_rot = rot.copy()
        self.anchor_trans = trans.copy()

    # ------------------------------------------------------------------
    def evaluate(self, depth: torch.Tensor, rot: np.ndarray,
                 trans: np.ndarray, fx: float, fy: float,
                 cx: float, cy: float,
                 z_min: float, z_max: float) -> tuple[bool, float]:
        """novelty를 재고 발화 여부를 돌려준다.

        anchor가 없으면 첫 프레임이므로 무조건 발화하고 anchor를 세운다.
        """
        if self.anchor_depth is None:
            self.set_anchor(depth, rot, trans)
            self.last_novelty, self.last_informative = 1.0, 1.0
            return True, 1.0

        h, w = depth.shape
        g = self.sample_grid(h, w)
        vv, uu = g[0], g[1]
        z = depth[vv, uu]

        # 유효 cell = 현재 depth가 측정된 곳. 여기가 분모의 출발점이다.
        valid = torch.isfinite(z) & (z >= z_min) & (z <= z_max)
        n_valid = int(valid.sum())
        informative = n_valid / g.shape[1]
        self.last_informative = informative

        # 볼 게 너무 적으면 판단 자체를 하지 않는다(벽에 바짝 붙은 경우 등).
        if informative < COV_MIN_INFORMATIVE:
            self.last_novelty = 0.0
            return False, 0.0

        # 현재 카메라 → 3D 복원 → world
        zc = z[valid]
        uc = uu[valid].to(torch.float32)
        vc = vv[valid].to(torch.float32)
        x = (uc - cx) * zc / fx
        y = (vc - cy) * zc / fy
        p_cam = torch.stack([x, y, zc], dim=1)

        R = torch.from_numpy(rot).to(self.device)
        t = torch.from_numpy(trans).to(self.device)
        p_world = p_cam @ R.T + t

        # world → anchor 카메라
        Ra = torch.from_numpy(self.anchor_rot).to(self.device)
        ta = torch.from_numpy(self.anchor_trans).to(self.device)
        p_anchor = (p_world - ta) @ Ra

        za = p_anchor[:, 2]
        ua = p_anchor[:, 0] * fx / za.clamp(min=1e-6) + cx
        va = p_anchor[:, 1] * fy / za.clamp(min=1e-6) + cy

        # anchor frustum 밖이면 그 시점에 못 보던 표면이다 → NEW
        inside = (za > 0) & (ua >= 0) & (ua < w) & (va >= 0) & (va < h)

        ui = ua.clamp(0, w - 1).long()
        vi = va.clamp(0, h - 1).long()
        z_anchor = self.anchor_depth[vi, ui]

        # anchor가 그 방향을 측정하지 못했으면(유리·암부) 판단 불가 → UNKNOWN.
        # 2분류 시절엔 hole 전체가 NEW로 집계되어 novelty가 영구히 부풀었다.
        hole = ~(torch.isfinite(z_anchor)
                 & (z_anchor >= z_min) & (z_anchor <= z_max))
        unknown = inside & hole

        rel = (za - z_anchor).abs() / z_anchor.clamp(min=1e-6)
        seen = inside & ~hole & (rel <= COV_BAND)
        new = ~inside | (inside & ~hole & (rel > COV_BAND))

        denom = int(seen.sum()) + int(new.sum())
        if denom == 0:
            self.last_novelty = 0.0
            return False, 0.0

        novelty = float(int(new.sum())) / denom
        self.last_novelty = novelty

        fire = novelty > self.tau
        if fire:
            # ratchet — 발화할 때만 기준을 옮긴다
            self.set_anchor(depth, rot, trans)
        return fire, novelty


class TrackStore:
    """임시 작업 버퍼 — 장기 저장소가 아니다.

    보유 대상은 "직전 프레임의 물체 목록"뿐이다. 현재 가시 물체와 최근
    patience 프레임 안에 seg가 놓친 소수만 들어 있어, 시간이 지나도 크기가
    늘지 않는다. 화면에서 사라진 물체의 기억은 여기 없고 전부 DA에 있다.

    매 프레임 덮어쓰는 이유는 데이터 축적이 아니라 비교 기준의 유지보수다.
    이 버퍼가 답하는 질문이 "t의 detection이 t−1의 누구인가"라서, 기준이
    직전 프레임이 아니면 조금씩 움직이는 물체의 mask 겹침이 무너진다.
    """

    def __init__(self, mask_h: int, mask_w: int, device: str) -> None:
        self.device = device
        self.mask_h, self.mask_w = mask_h, mask_w
        self.cap = ARENA_INIT
        self.count = 0                       # arena에서 실제로 쓰는 행 수
        self.next_id = 1                     # 단조 증가 · 재사용 없음

        self.alive = torch.zeros(self.cap, dtype=torch.bool, device=device)
        self.mask = torch.zeros(
            (self.cap, mask_h * mask_w), dtype=torch.bool, device=device
        )
        self.area = torch.zeros(self.cap, dtype=torch.float32, device=device)
        self.pos = torch.zeros((self.cap, 3), dtype=torch.float32, device=device)
        self.haspos = torch.zeros(self.cap, dtype=torch.bool, device=device)

        # counter는 CPU에 둔다. gate 판정이 boolean·정수 비교뿐이라
        # GPU에 올릴 이유가 없고, 매 프레임 D2H를 부르는 편이 더 비싸다.
        self.tid = np.zeros(self.cap, dtype=np.uint32)
        self.born = np.zeros(self.cap, dtype=np.int64)
        self.last = np.zeros(self.cap, dtype=np.int64)
        self.embedded = np.zeros(self.cap, dtype=bool)

    # ------------------------------------------------------------------
    def grow(self) -> None:
        """arena가 꽉 차면 2배로. tracklet_id는 그대로 따라간다."""
        new_cap = self.cap * 2

        def ext_t(t):
            pad = torch.zeros((new_cap - self.cap, *t.shape[1:]),
                              dtype=t.dtype, device=self.device)
            return torch.cat([t, pad], dim=0)

        self.alive = ext_t(self.alive)
        self.mask = ext_t(self.mask)
        self.area = ext_t(self.area)
        self.pos = ext_t(self.pos)
        self.haspos = ext_t(self.haspos)

        pad = new_cap - self.cap
        self.tid = np.concatenate([self.tid, np.zeros(pad, np.uint32)])
        self.born = np.concatenate([self.born, np.zeros(pad, np.int64)])
        self.last = np.concatenate([self.last, np.zeros(pad, np.int64)])
        self.embedded = np.concatenate([self.embedded, np.zeros(pad, bool)])
        self.cap = new_cap

    def live_rows(self) -> np.ndarray:
        """살아있는 행의 인덱스. 점수 행렬의 열 순서가 된다."""
        return np.nonzero(self.alive[: self.count].cpu().numpy())[0]

    # ---------------------------------------------------- 행의 운명 3종
    def match_row(self, row: int, mask, area, pos, haspos, frame: int) -> None:
        """운명 ① 매칭된 행 — 이번 프레임 관측으로 in-place 교체.

        위치 평활은 하지 않는다. 30Hz 연속 프레임에서 온전히 보이는 물체의
        관측 노이즈는 cm 수준이라 0.3m gate 대비 무시할 수 있고, "frontend는
        관측 그대로, 추정은 backend" 원칙에도 맞는다. 유효 centroid가 있는
        검출만 위치를 덮어쓴다.
        """
        self.mask[row] = mask
        self.area[row] = area
        if haspos:
            self.pos[row] = pos
            self.haspos[row] = True
        self.last[row] = frame

    def birth_row(self, mask, area, pos, haspos, frame: int) -> int:
        """운명 ② birth — 말단에 새 행. cause-agnostic 새 id.

        신규든 재등장이든 부분 마스크든 원인을 따지지 않는다. occlusion 분류도
        복구도 하지 않는다. 재통합(1=51)은 DA many-to-one이 할 일이다.
        """
        if self.count >= self.cap:
            self.grow()
        row = self.count
        self.count += 1

        self.alive[row] = True
        self.mask[row] = mask
        self.area[row] = area
        self.pos[row] = pos
        self.haspos[row] = bool(haspos)
        self.tid[row] = self.next_id
        self.born[row] = frame
        self.last[row] = frame
        self.embedded[row] = False
        self.next_id += 1
        return row

    def retire_stale(self, frame: int, patience: int) -> int:
        """운명 ③ 미매칭 행 — 값 불변 대기, patience 초과 시 alive 해제.

        새 관측이 없으므로 쓸 값 자체가 없다. 즉시 삭제도 외삽도 기각이다.
        마지막 관측을 보존해 두면 patience 안에 재등장할 때 같은 id로 다시
        매칭된다.
        """
        n = self.count
        if n == 0:
            return 0
        stale = (frame - self.last[:n]) > patience
        drop = stale & self.alive[:n].cpu().numpy()
        if drop.any():
            idx = torch.from_numpy(np.nonzero(drop)[0]).to(self.device)
            self.alive[idx] = False
        return int(drop.sum())

    def compact(self) -> None:
        """죽은 행을 실제로 걷어내는 유일한 지점. tracklet_id는 불변."""
        n = self.count
        keep = np.nonzero(self.alive[:n].cpu().numpy())[0]
        k = len(keep)
        if k == n:
            return
        kt = torch.from_numpy(keep).to(self.device)

        self.mask[:k] = self.mask[kt]
        self.area[:k] = self.area[kt]
        self.pos[:k] = self.pos[kt]
        self.haspos[:k] = self.haspos[kt]
        self.alive[:k] = True
        self.alive[k:n] = False

        self.tid[:k] = self.tid[keep]
        self.born[:k] = self.born[keep]
        self.last[:k] = self.last[keep]
        self.embedded[:k] = self.embedded[keep]
        self.count = k


class GeoTrackerNode(Node):
    def __init__(self) -> None:
        super().__init__("geotracker_node")

        self.declare_parameter("segment_topic", "/segment_image")
        self.declare_parameter("instance_topic", "/instance_3d_set")
        self.declare_parameter("tracklet_topic", "/tracklet_set")
        self.declare_parameter("depth_topic", "/camera/depth")
        self.declare_parameter("camera_info_topic", "/camera/info")
        self.declare_parameter("pose_topic", "/pose")
        self.declare_parameter("coverage_tau", COV_TAU)
        self.declare_parameter("kf_min_gap", KF_MIN_GAP)
        self.declare_parameter("coverage_rebirth", COVERAGE_REBIRTH)
        self.declare_parameter("depth_scale_m", 0.001)
        self.declare_parameter("minimum_depth_m", 0.1)
        self.declare_parameter("maximum_depth_m", 10.0)
        self.declare_parameter("use_identity_pose_when_missing", True)
        self.declare_parameter("veto_m", VETO_M)
        self.declare_parameter("tau", TAU)
        self.declare_parameter("patience", PATIENCE)
        self.declare_parameter("birth_min_age", BIRTH_MIN_AGE)
        self.declare_parameter("birth_gap", BIRTH_GAP)
        self.declare_parameter("a0", A0)
        self.declare_parameter("s", S)
        # Hungarian은 shadow A/B에서 기각됐다 — proxy(tracklet -11%,
        # revival -29%)는 유리했지만 uHumans2 GT purity가 두 시퀀스 모두
        # 떨어졌다. 전역 최적화가 확실한 매칭을 희생해 tau 근접 쌍을 구제한
        # 결과다. 비교용으로만 남긴다.
        self.declare_parameter("assign_mode", "greedy")
        self.declare_parameter("device", "cuda")
        self.declare_parameter("haspos_floor", 10)
        self.declare_parameter("max_cache", 30)
        self.declare_parameter("verbose", False)

        g = self.get_parameter
        self.veto_m = float(g("veto_m").value)
        self.tau = float(g("tau").value)
        self.patience = int(g("patience").value)
        self.birth_min_age = int(g("birth_min_age").value)
        self.birth_gap = int(g("birth_gap").value)
        self.a0 = float(g("a0").value)
        self.s = float(g("s").value)
        self.assign_mode = str(g("assign_mode").value).strip().lower()
        if self.assign_mode not in ("greedy", "hungarian"):
            raise ValueError(
                f"assign_mode는 greedy 또는 hungarian이어야 합니다: "
                f"{self.assign_mode}"
            )
        self.haspos_floor = int(g("haspos_floor").value)
        self.max_cache = int(g("max_cache").value)
        self.verbose = bool(g("verbose").value)
        self.coverage_tau = float(g("coverage_tau").value)
        self.kf_min_gap = int(g("kf_min_gap").value)
        self.coverage_rebirth = bool(g("coverage_rebirth").value)
        self.depth_scale_m = float(g("depth_scale_m").value)
        self.z_min = float(g("minimum_depth_m").value)
        self.z_max = float(g("maximum_depth_m").value)
        self.identity_ok = bool(g("use_identity_pose_when_missing").value)

        want = str(g("device").value)
        self.device = want if (want == "cpu" or torch.cuda.is_available()) \
            else "cpu"

        # a0/s ≤ ln19가 깨지면 depth 없는 객체가 iou만으로는 매칭될 수 없다.
        ratio = self.a0 / self.s
        if ratio > 2.944:
            self.get_logger().warn(
                f"a0/s = {ratio:.2f} > ln19(2.944). depth-dropout 객체가 "
                "iou-only로 매칭되지 못합니다. s를 키우거나 a0를 줄이세요."
            )

        self.store: TrackStore | None = None
        self.coverage: CoverageGate | None = None
        self.frame_idx = 0
        self.last_birth_frame = -10**9
        self.last_keyframe = -10**9
        self.fx = self.fy = self.cx = self.cy = None
        self.warned_no_depth = False

        # header.stamp이 frame key다. 두 입력이 같은 stamp로 도착하면 처리한다.
        self.seg_cache: dict[tuple[int, int], ImageMsg] = {}
        self.inst_cache: dict[tuple[int, int], Instance3DSet] = {}
        # depth·pose는 coverage 전용이라 TrackStore를 거치지 않는다.
        # 이것들이 없어도 추적은 계속돼야 하므로 처리를 막지 않는다.
        self.depth_cache: dict[tuple[int, int], ImageMsg] = {}
        self.pose_cache: dict[tuple[int, int], PoseWithCovarianceStamped] = {}

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.create_subscription(
            ImageMsg, str(g("segment_topic").value), self.on_segment, qos
        )
        self.create_subscription(
            Instance3DSet, str(g("instance_topic").value),
            self.on_instances, 10,
        )
        self.create_subscription(
            ImageMsg, str(g("depth_topic").value), self.on_depth, qos
        )
        self.create_subscription(
            CameraInfo, str(g("camera_info_topic").value), self.on_info, 10
        )
        self.create_subscription(
            PoseWithCovarianceStamped, str(g("pose_topic").value),
            self.on_pose, 10,
        )
        self.pub = self.create_publisher(
            TrackletSet, str(g("tracklet_topic").value), 10
        )

        self.get_logger().info(
            f"Geometric Tracker: {g('segment_topic').value} + "
            f"{g('instance_topic').value} -> {g('tracklet_topic').value} | "
            f"device={self.device} assign={self.assign_mode} "
            f"veto={self.veto_m}m tau={self.tau} "
            f"patience={self.patience}f birth_age={self.birth_min_age} "
            f"a0={self.a0:g} s={self.s:g} | gate: coverage_tau="
            f"{self.coverage_tau} kf_min_gap={self.kf_min_gap}"
            + (" | coverage_rebirth=ON(문서 설계와 다름: coverage 발화 시 "
               "가시 tracklet에 새 id를 다시 발급한다)"
               if self.coverage_rebirth else "")
        )

    # ------------------------------------------------------------------
    # 입력 — 두 토픽을 header.stamp으로 짝짓는다
    # ------------------------------------------------------------------
    @staticmethod
    def key(stamp) -> tuple[int, int]:
        return (stamp.sec, stamp.nanosec)

    def trim(self, cache: dict) -> None:
        while len(cache) > self.max_cache:
            del cache[next(iter(cache))]

    def on_segment(self, msg: ImageMsg) -> None:
        self.seg_cache[self.key(msg.header.stamp)] = msg
        self.trim(self.seg_cache)
        self.try_process(self.key(msg.header.stamp))

    def on_instances(self, msg: Instance3DSet) -> None:
        self.inst_cache[self.key(msg.header.stamp)] = msg
        self.trim(self.inst_cache)
        self.try_process(self.key(msg.header.stamp))

    def on_depth(self, msg: ImageMsg) -> None:
        self.depth_cache[self.key(msg.header.stamp)] = msg
        self.trim(self.depth_cache)

    def on_info(self, msg: CameraInfo) -> None:
        self.fx, self.fy = float(msg.k[0]), float(msg.k[4])
        self.cx, self.cy = float(msg.k[2]), float(msg.k[5])

    def on_pose(self, msg: PoseWithCovarianceStamped) -> None:
        self.pose_cache[self.key(msg.header.stamp)] = msg
        self.trim(self.pose_cache)

    def try_process(self, k: tuple[int, int]) -> None:
        """두 입력이 다 모인 stamp만 처리한다. 둘 다 SAM의 헤더를 물려받으므로
        정확히 같은 값이고, 근사 매칭이 필요 없다."""
        if k not in self.seg_cache or k not in self.inst_cache:
            return
        seg = self.seg_cache.pop(k)
        inst = self.inst_cache.pop(k)
        try:
            self.step(seg, inst)
        except Exception as exc:                      # noqa: BLE001
            self.get_logger().error(
                f"tracking failed: {type(exc).__name__}: {exc}"
            )

    # ------------------------------------------------------------------
    # 한 프레임 처리
    # ------------------------------------------------------------------
    def step(self, seg: ImageMsg, inst: Instance3DSet) -> None:
        self.frame_idx += 1

        masks, areas, cents, haspos, quality, depth_frac = self.unpack(
            seg, inst
        )
        n = masks.shape[0]

        if self.store is None:
            self.store = TrackStore(seg.height, seg.width, self.device)

        rows = self.store.live_rows()
        assign, margin = self.associate(masks, areas, cents, haspos, rows)
        tids, margins = self.settle(
            assign, margin, rows, masks, areas, cents, haspos
        )

        # gate — 셋 중 하나라도 참이면 발화(OR). ambiguity는 구축 예정이다.
        # 대상이 다르다: coverage는 가시 객체 전체, birth는 해당 객체만.
        #
        # coverage를 발행보다 먼저 판정한다. rebirth가 켜져 있으면 이 프레임의
        # tracklet_id가 바뀌므로, 바뀐 값이 같은 프레임 메시지에 실려야 한다.
        fired_cov = self.gate_coverage(self.key(seg.header.stamp))
        if fired_cov and self.coverage_rebirth:
            tids, margins = self.rebirth_visible(tids, margins)

        self.publish(inst, tids, margins, quality, depth_frac)

        fired_birth = self.gate_birth()
        if fired_cov or fired_birth:
            self.last_keyframe = self.frame_idx

        self.housekeep()

        if self.verbose:
            live = int(self.store.alive[: self.store.count].sum())
            self.get_logger().info(
                f"frame={self.frame_idx} det={n} live={live} "
                f"born={self.store.next_id - 1}",
                throttle_duration_sec=1.0,
            )

    # ------------------------------------------------------------------
    # 1) 입력 풀기 — 라벨맵에서 인스턴스별 마스크를 복원한다
    # ------------------------------------------------------------------
    def unpack(self, seg: ImageMsg, inst: Instance3DSet):
        """wire에는 라벨맵 한 장뿐이다. segment_ids가 어떤 픽셀값이 몇 번
        인스턴스인지 알려주므로 (labels == sid)로 복원하면 문서가 말하는
        masks (N, H, W)와 같은 것이 나온다.

        반환은 전부 detection 순서(=Instance3DSet의 배열 순서)를 따른다.
        index는 identity가 아니다 — 검출 순서는 프레임마다 바뀐다.
        """
        labels = np.frombuffer(seg.data, np.uint8).reshape(seg.height, seg.width)
        sids = np.frombuffer(bytes(inst.segment_ids), np.uint8)

        lab = torch.from_numpy(labels.copy()).to(self.device)
        sid_t = torch.from_numpy(sids.copy().astype(np.int16)).to(self.device)

        # (N, H*W) bool — 전 인스턴스를 한 번에 broadcast로 만든다
        masks = (lab.reshape(1, -1) == sid_t.reshape(-1, 1))
        areas = masks.sum(dim=1).to(torch.float32)

        cents = np.array(
            [[p.x, p.y, p.z] for p in inst.center_world_m], dtype=np.float32
        ).reshape(-1, 3)
        cent_t = torch.from_numpy(cents).to(self.device)

        # centroid가 유효한 검출만 거리 항에 참여시킨다. 이 마스크가 없으면
        # 위치 없는 쌍끼리 d=0 → cen=1이 되어 정당한 소형 매칭을 눌러버린다.
        #
        # haspos = counts >= floor. 점이 몇 개 안 되는 검출의 centroid는 믿을
        # 값이 아니므로 거리 항에서 빼고 IoU만으로 판정하게 둔다.
        # 하한이 절대값이라 mask 대비 1% 유효 depth로도 통과한다는 한계가
        # 있고, 그래서 depth 유효율은 defect signal로 따로 내보낸다.
        counts = np.array([c.width for c in inst.instance_points], np.int64)
        haspos = torch.from_numpy(
            np.isfinite(cents).all(axis=1)
            & (np.abs(cents).sum(axis=1) > 0)
            & (counts > self.haspos_floor)
        ).to(self.device)

        # 무가공 통과할 결함신호. 판단하지 않고 숫자만 붙여 DA로 넘긴다.
        quality = np.asarray(inst.geometry_quality, np.float32)
        depth_frac = counts.astype(np.float32) / np.maximum(
            areas.cpu().numpy(), 1.0
        )

        return masks, areas, cent_t, haspos, quality, depth_frac

    # ------------------------------------------------------------------
    # 2) 점수 행렬 (GPU · 전 조합 · 대응 미확정)
    # ------------------------------------------------------------------
    def associate(self, masks, areas, cents, haspos, rows: np.ndarray):
        """all-pairs 점수 행렬을 만들고 greedy로 대응을 확정한다.

        GPU는 점수만 만들고, 대응 확정은 CPU에서 단 한 단계로 끝낸다.
        CPU로 내려가는 것은 [N,T] 행렬(수 KB)뿐이고 픽셀은 넘어가지 않는다.
        """
        n = masks.shape[0]
        t = len(rows)
        if n == 0 or t == 0:
            return np.full(n, -1, np.int64), np.full(n, -1.0, np.float32)

        st = self.store
        idx = torch.from_numpy(rows).to(self.device)
        m_prev = st.mask[idx]
        a_prev = st.area[idx]
        c_prev = st.pos[idx]
        h_prev = st.haspos[idx]

        # inter = binary dot product = 교집합 픽셀 수.
        # inner dim이 H*W로 고정이라 N != T여도 그대로 성립한다.
        inter = (masks.to(torch.float32) @ m_prev.to(torch.float32).T)
        union = areas.reshape(-1, 1) + a_prev.reshape(1, -1) - inter
        iou = inter / union.clamp(min=1.0)

        # d는 world centroid 거리다. 카메라가 움직여도 pose가 상쇄하므로
        # 물체가 실제로 움직인 거리만 남는다.
        d = torch.cdist(cents, c_prev)
        both = haspos.reshape(-1, 1) & h_prev.reshape(1, -1)
        cen = (1.0 - d / self.veto_m).clamp(min=0.0)
        cen = torch.where(both, cen, torch.zeros_like(cen))

        # w는 검출 자기 면적으로 정해진다(교집합 아님).
        # 큰 물체는 마스크를, 작은 물체는 3D 거리를 믿는다.
        w = torch.sigmoid((areas - self.a0) / self.s).reshape(-1, 1)
        fused = w * (1.0 + iou) + (1.0 - w) * cen

        # hard veto — 화면상 우연히 겹친 쌍도 3D에서 멀면 기각.
        # 위치를 모르는 쌍은 거리로 기각하지 않는다(iou만으로 살아남을 수 있음).
        veto = both & (d > self.veto_m)
        fused = torch.where(veto, torch.full_like(fused, -1.0), fused)

        f = fused.cpu().numpy()
        return (self.hungarian(f) if self.assign_mode == "hungarian"
                else self.greedy(f))

    # ------------------------------------------------------------------
    def score_margin(self, fused: np.ndarray) -> np.ndarray:
        """margin = 행별 top1 − top2. 같은 행렬의 부산물이라 추가 연산이 없다.

        1등과 2등이 가까울수록 애매한 매칭이라는 뜻이고, 판단은 DA가 한다.
        """
        n, t = fused.shape
        if t >= 2:
            part = np.partition(fused, -2, axis=1)
            return (part[:, -1] - part[:, -2]).astype(np.float32)
        if t == 1:
            return fused[:, 0].astype(np.float32)
        return np.full(n, -1.0, np.float32)

    # ------------------------------------------------------------------
    def hungarian(self, fused: np.ndarray):
        """전역 최적 1:1 배정. greedy의 chained displacement를 없앤다.

        greedy는 국소적으로만 최선을 고르므로, A가 B의 유일한 후보를 선점하면
        B는 갈 곳이 없어져 birth가 난다. 실측에서 매칭 실패의 49%가 이것이었다.

        정식화(문서 확정):
          비허용 쌍 cost 0 = 무매칭이 공짜  →  배정 후 tau로 다시 거른다
        cost를 음수(-fused)로 두면 최소화가 곧 점수 최대화가 되고, 비허용 쌍은
        0이라 굳이 고를 이유가 없다. 규모가 25~45라 비용은 사실상 0이다.
        """
        n, t = fused.shape
        assign = np.full(n, -1, np.int64)
        margin = self.score_margin(fused)

        allowed = fused >= self.tau
        if not allowed.any():
            return assign, margin

        cost = np.where(allowed, -fused, 0.0).astype(np.float64)
        rr, cc = linear_sum_assignment(cost)
        for r, c in zip(rr, cc):
            # 배정 후 tau filter — 무매칭이 공짜였으므로 걸러야 한다
            if fused[r, c] >= self.tau:
                assign[r] = c
        return assign, margin

    # ------------------------------------------------------------------
    # 3) 배정 (CPU · 단 한 단계)
    # ------------------------------------------------------------------
    def greedy(self, fused: np.ndarray):
        """내림차순 flat 순회 · 행과 열을 각각 한 번씩만 쓴다.

        1:1 배타 배정이므로 단일 detection이 여러 tracklet을 흡수하는 일은
        구조적으로 불가능하다. 큰 물체가 [1,2] 밴드에 있어 먼저 잠기는데,
        증거가 확실한 것부터 확정하는 편이 안전하다.
        """
        n, t = fused.shape
        assign = np.full(n, -1, np.int64)
        margin = self.score_margin(fused)

        order = np.argsort(fused, axis=None)[::-1]
        used_row = np.zeros(n, bool)
        used_col = np.zeros(t, bool)
        for flat in order:
            r, c = divmod(int(flat), t)
            if fused[r, c] < self.tau:
                break                       # 내림차순이라 이후는 볼 필요 없다
            if used_row[r] or used_col[c]:
                continue
            assign[r] = c
            used_row[r] = True
            used_col[c] = True

        return assign, margin

    # ------------------------------------------------------------------
    # 4) 행의 운명을 확정한다
    # ------------------------------------------------------------------
    def settle(self, assign, margin, rows, masks, areas, cents, haspos):
        """배정 결과를 TrackStore에 반영하고 detection별 tracklet_id를 낸다."""
        st = self.store
        n = masks.shape[0]
        tids = np.zeros(n, np.uint32)
        margins = np.full(n, -1.0, np.float32)

        for i in range(n):
            col = int(assign[i])
            hp = bool(haspos[i])
            if col >= 0:
                row = int(rows[col])
                st.match_row(row, masks[i], areas[i], cents[i], hp,
                             self.frame_idx)
                tids[i] = st.tid[row]
                margins[i] = margin[i]
            else:
                row = st.birth_row(masks[i], areas[i], cents[i], hp,
                                   self.frame_idx)
                tids[i] = st.tid[row]
                margins[i] = -1.0           # 경쟁 후보가 없었다

        return tids, margins

    # ------------------------------------------------------------------
    def rebirth_visible(self, tids, margins):
        """coverage 발화 시 가시 tracklet을 전부 birth로 다시 취급한다.

        새 id · born 갱신 · embedded 해제 · margin -1. 마스크와 위치는 그대로
        두므로 다음 프레임 매칭은 이어진다. 바뀌는 것은 이름뿐이다.

        새 id 자체가 "CLIP을 다시 돌려라"는 신호가 되어, EncodingRequest 같은
        별도 토픽 없이 /tracklet_set만으로 재인코딩을 전달할 수 있다.

        주의 — 문서 설계와 다르다. 문서에서 coverage는 "뷰가 바뀌어도 같은
        물체"라는 전제 위에서 물체당 다중 시점 embedding을 쌓는 경로다. 여기서
        id를 새로 주면 시점마다 다른 물체가 되므로 그 누적은 성립하지 않는다.
        coverage_rebirth:=false로 끌 수 있다.
        """
        st = self.store
        n = st.count
        if n == 0:
            return tids, margins
        live = st.alive[:n].cpu().numpy() & (st.last[:n] == self.frame_idx)
        rows = np.nonzero(live)[0]
        if len(rows) == 0:
            return tids, margins

        remap = {}
        for r in rows:
            remap[int(st.tid[r])] = st.next_id
            st.tid[r] = st.next_id
            st.next_id += 1
            st.born[r] = self.frame_idx
            st.embedded[r] = False

        out = tids.copy()
        for i in range(len(out)):
            new_id = remap.get(int(tids[i]))
            if new_id is not None:
                out[i] = new_id
                margins[i] = -1.0           # birth로 취급한다
        return out, margins

    # ------------------------------------------------------------------
    # 5) 발행 — 매 프레임 full snapshot (keyframe 여부와 무관)
    # ------------------------------------------------------------------
    def publish(self, inst: Instance3DSet, tids, margins,
                quality, depth_frac) -> None:
        """그 프레임에 관측된 tracklet의 데이터만 내보낸다.

        cloud와 결함신호는 무가공 통과다 — 병합도 해석도 하지 않는다.
        누적은 DA, 해석도 DA. Tracker는 숫자만 붙인다.

        tracklet_semantics는 sparse event라 CLIP 결과가 도착한 프레임에만
        채워진다. 지금은 CLIP 경로가 없으므로 항상 비어 있다.
        """
        out = TrackletSet()
        out.header = inst.header

        for i in range(len(tids)):
            tr = Tracklet()
            tr.tracklet_id = int(tids[i])
            tr.tracklet_geometry = inst.instance_points[i]
            tr.tracklet_semantics = []
            tr.geometry_quality = float(quality[i]) if i < len(quality) else 0.0
            tr.depth_fraction = float(depth_frac[i])
            tr.margin = float(margins[i])
            out.tracklets.append(tr)

        self.pub.publish(out)

    # ------------------------------------------------------------------
    # 6a) Keyframe Gate — coverage 조건
    # ------------------------------------------------------------------
    def gate_coverage(self, k: tuple[int, int]) -> bool:
        """새 시점을 봤는지 판정한다. 발화하면 가시 객체 전체를 재인코딩한다.

        depth·pose는 coverage 전용이라 TrackStore를 거치지 않는다. 그리고
        이것들이 없다고 추적이 멈추면 안 되므로, 못 받으면 조용히 건너뛴다.
        """
        if self.frame_idx - self.last_keyframe < self.kf_min_gap:
            return False
        if None in (self.fx, self.fy, self.cx, self.cy):
            return False

        depth_msg = self.depth_cache.pop(k, None)
        if depth_msg is None:
            if not self.warned_no_depth:
                self.warned_no_depth = True
                self.get_logger().warn(
                    "depth를 못 받아 coverage 판정을 건너뜁니다. "
                    "추적과 birth gate는 그대로 동작합니다."
                )
            return False

        pose = self.pose_cache.pop(k, None)
        if pose is None and not self.identity_ok:
            return False

        rot = np.eye(3, dtype=np.float32)
        trans = np.zeros(3, dtype=np.float32)
        if pose is not None:
            p = pose.pose.pose
            rot = quat_to_rot(p.orientation.x, p.orientation.y,
                              p.orientation.z, p.orientation.w)
            trans = np.array([p.position.x, p.position.y, p.position.z],
                             dtype=np.float32)

        depth = self.to_depth_m(depth_msg)
        if depth is None:
            return False
        if self.coverage is None:
            self.coverage = CoverageGate(self.device, self.coverage_tau)

        fire, novelty = self.coverage.evaluate(
            depth, rot, trans, self.fx, self.fy, self.cx, self.cy,
            self.z_min, self.z_max,
        )
        if not fire:
            return False

        # TODO(CLIP): 가시 객체 전체를 EncodingRequest로 보낸다.
        # coverage만 전체인 이유는 뷰가 바뀌면 같은 물체도 다른 시점이 되어,
        # 물체당 다중 시점 embedding을 쌓는 경로가 여기이기 때문이다.
        st = self.store
        visible = []
        if st is not None and st.count:
            n = st.count
            live = st.alive[:n].cpu().numpy() & (st.last[:n] == self.frame_idx)
            visible = [int(st.tid[r]) for r in np.nonzero(live)[0]]

        self.get_logger().info(
            f"[gate/coverage] novelty={novelty:.3f} "
            f"(informative={self.coverage.last_informative:.2f}) "
            f"→ 가시 객체 {len(visible)}개 재인코딩",
            throttle_duration_sec=2.0,
        )
        return True

    def to_depth_m(self, msg: ImageMsg):
        """depth 메시지를 미터 단위 GPU 텐서로. 16UC1과 32FC1만 받는다."""
        if msg.encoding == "16UC1":
            raw = np.frombuffer(msg.data, np.uint16).reshape(
                msg.height, msg.width)
            arr = raw.astype(np.float32) * self.depth_scale_m
        elif msg.encoding == "32FC1":
            arr = np.frombuffer(msg.data, np.float32).reshape(
                msg.height, msg.width)
        else:
            self.get_logger().error(
                f"지원하지 않는 depth encoding: {msg.encoding}",
                throttle_duration_sec=5.0,
            )
            return None
        return torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)

    # ------------------------------------------------------------------
    # 6b) Keyframe Gate — birth 조건
    # ------------------------------------------------------------------
    def gate_birth(self) -> list[int]:
        """alive ∧ 직전 프레임 관측 ∧ age ≥ 10 ∧ ¬embedded.

        TrackStore의 boolean·counter만 본다. 픽셀에 접근하지 않아 O(1)이다.
        age 10은 30fps에서 0.33초 연속 생존이고, 수 프레임 내 사라지는
        FastSAM 노이즈 검출이 CLIP을 소모하는 것을 사전에 차단한다.

        coverage가 못 잡는 상황(시야는 그대로인데 객체만 새로 진입)을
        담당한다. coverage와 ambiguity는 아직 구축 전이다.
        """
        st = self.store
        if st is None or st.count == 0:
            return []
        if self.frame_idx - self.last_birth_frame < self.birth_gap:
            return []

        n = st.count
        alive = st.alive[:n].cpu().numpy()
        visible = st.last[:n] == self.frame_idx
        age = self.frame_idx - st.born[:n]
        ready = alive & visible & (age >= self.birth_min_age) & ~st.embedded[:n]

        rows = np.nonzero(ready)[0]
        if len(rows) == 0:
            return []

        self.last_birth_frame = self.frame_idx

        # TODO(CLIP): EncodingRequest = [crops (K,3,224,224), wpatch (K,49),
        # tracklet_id (K,)] 를 async 큐에 넣는다. 결과는 ~1프레임 뒤 event로
        # 도착하고, 그때 embedded 비트를 세운다. CLIP 노드·메시지가 아직
        # 없으므로 지금은 발화 사실만 남긴다.
        self.get_logger().info(
            f"[gate/birth] {len(rows)}개 tracklet이 CLIP 대상: "
            f"{[int(st.tid[r]) for r in rows[:8]]}",
            throttle_duration_sec=2.0,
        )
        return [int(st.tid[r]) for r in rows]

    # ------------------------------------------------------------------
    # 7) 정리
    # ------------------------------------------------------------------
    def housekeep(self) -> None:
        st = self.store
        st.retire_stale(self.frame_idx, self.patience)
        if self.frame_idx % COMPACT_EVERY == 0:
            st.compact()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GeoTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
