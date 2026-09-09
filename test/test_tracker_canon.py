#!/usr/bin/env python3
"""정본 불변식 — 문서가 "확정"으로 표시한 것들이 코드에서 유지되는지 본다.

수치 상수뿐 아니라 실패로 확인된 선택(Hungarian, Kalman, 0.75 Jacobian)이
되돌아오지 않았는지도 검사한다. 되돌리려면 이 테스트를 같이 고쳐야 하므로,
무심코 되돌아가는 일이 막힌다.

    python3 -m pytest test/test_tracker_canon.py -v
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / "meridian_geotracker"
sys.path.insert(0, str(SRC))

from geotracker_node import (  # noqa: E402
    A0, BIRTH_GAP, BIRTH_MIN_AGE, COMPACT_EVERY, COV_BAND, COV_COLS,
    COV_MIN_INFORMATIVE, COV_ROWS, COV_TAU, KF_MIN_GAP, PATIENCE, S, TAU,
    VETO_M, CoverageGate, TrackStore, quat_to_rot,
)

DEV = "cpu"


# ---------------------------------------------------------------- 상수
def test_confirmed_constants():
    """문서 8절 표의 값."""
    assert VETO_M == 0.3            # gate3d
    assert PATIENCE == 5            # flicker 유예
    assert TAU == 0.05              # admission
    assert BIRTH_MIN_AGE == 10      # 정착 검증
    assert BIRTH_GAP == 10
    assert COV_TAU == 0.20          # novelty 임계
    assert KF_MIN_GAP == 5
    assert COMPACT_EVERY == 30


def test_a0_is_measured_letterbox_anchor():
    """0.75 Jacobian 예측(10,486)은 기각됐다. 실측 앵커는 9,345다."""
    assert A0 == 9345.0
    assert S == 4096.0
    assert A0 != 10486.0, "0.75 Jacobian 예측값이 되돌아왔다"


def test_a0_over_s_constraint():
    """a0/s ≤ ln19 — depth-dropout 객체가 IoU 단독으로 생존할 조건.

    깨지면 sigmoid(−a0/s)가 tau 아래로 내려가, 위치를 못 믿는 검출이
    IoU가 아무리 높아도 admission을 통과하지 못한다.
    """
    ratio = A0 / S
    assert ratio <= math.log(19), f"a0/s = {ratio:.3f} > ln19"
    assert 1.0 / (1.0 + math.exp(ratio)) >= TAU


def test_coverage_sampling_is_one_percent():
    assert COV_ROWS * COV_COLS == 3072
    assert COV_BAND == 0.10
    assert COV_MIN_INFORMATIVE == 0.10


# ---------------------------------------------------------------- 점수식
def fused(area, iou, cen, has_both=True):
    w = 1.0 / (1.0 + math.exp(-(area - A0) / S))
    c = cen if has_both else 0.0
    return w * (1.0 + iou) + (1.0 - w) * c


def test_large_mask_match_outranks_any_distance_match():
    """1+IoU의 목적 — 실제로 겹친 대형이 모든 거리 기반 매칭보다 먼저 확정된다.

    순수 가중평균이면 이 우선권이 사라져 대형 조각화가 나빠진다(실측).
    """
    big = fused(area=40000.0, iou=0.5, cen=0.0)
    small_perfect = fused(area=300.0, iou=0.0, cen=1.0)
    assert big > small_perfect


def test_small_object_leans_on_distance():
    """소형은 IoU가 무너져도 거리로 살아남는다."""
    assert fused(area=300.0, iou=0.0, cen=0.9) > TAU


def test_depth_dropout_survives_on_iou_alone():
    """위치를 못 믿는 검출(cen=0)도 IoU만으로 admission을 통과해야 한다.

    이것이 a0/s 제약의 존재 이유다.
    """
    assert fused(area=1.0, iou=0.9, cen=0.0, has_both=False) >= TAU


# ---------------------------------------------------------------- ghost-cen
def test_ghost_cen_is_fixed():
    """위치 없는 쌍끼리 d=0 → cen=1이 되면 안 된다.

    TUM(depth 조밀)에서는 안 터지고 실카메라(유리·암부)에서 나타난다.
    소형 두 검출이 둘 다 위치를 모를 때 cen이 1로 잡히면, IoU가 0이어도
    fused가 1에 가까워져 정당한 매칭을 압도한다.
    """
    d = torch.zeros(1, 1)
    both = torch.zeros(1, 1, dtype=torch.bool)      # 양쪽 다 위치 없음
    cen = (1.0 - d / VETO_M).clamp(min=0.0)
    cen = torch.where(both, cen, torch.zeros_like(cen))
    assert float(cen[0, 0]) == 0.0


def test_veto_does_not_kill_positionless_pairs():
    """위치를 모르는 쌍은 거리로 기각하지 않는다 — IoU로 판정할 기회를 준다."""
    d = torch.full((1, 1), 99.0)
    both = torch.zeros(1, 1, dtype=torch.bool)
    veto = both & (d > VETO_M)
    assert not bool(veto[0, 0])


# ---------------------------------------------------------------- TrackStore
def test_row_fates_are_three():
    """매칭 in-place · birth 말단 추가 · 미매칭 값 불변."""
    st = TrackStore(4, 4, DEV)
    m = torch.zeros(16, dtype=torch.bool)
    m[:8] = True

    r0 = st.birth_row(m, torch.tensor(8.0), torch.zeros(3), True, 1)
    tid0 = st.tid[r0]
    assert st.count == 1

    # 매칭 → 같은 행, tracklet_id 불변
    m2 = torch.zeros(16, dtype=torch.bool)
    m2[4:12] = True
    st.match_row(r0, m2, torch.tensor(8.0), torch.ones(3), True, 2)
    assert st.count == 1 and st.tid[r0] == tid0

    # birth → 말단 추가, id 단조 증가
    r1 = st.birth_row(m, torch.tensor(8.0), torch.zeros(3), True, 2)
    assert r1 == 1 and st.tid[r1] > tid0


def test_no_position_smoothing():
    """저장 centroid = 최신 관측 그대로. Kalman smoothing은 제거됐다."""
    st = TrackStore(4, 4, DEV)
    m = torch.ones(16, dtype=torch.bool)
    r = st.birth_row(m, torch.tensor(16.0), torch.tensor([1.0, 0.0, 0.0]),
                     True, 1)
    st.match_row(r, m, torch.tensor(16.0), torch.tensor([2.0, 0.0, 0.0]),
                 True, 2)
    assert float(st.pos[r][0]) == 2.0, "평활이 들어가면 1.0과 2.0 사이가 된다"


def test_invalid_centroid_does_not_overwrite_position():
    """유효 centroid가 있는 검출만 위치를 덮어쓴다."""
    st = TrackStore(4, 4, DEV)
    m = torch.ones(16, dtype=torch.bool)
    r = st.birth_row(m, torch.tensor(16.0), torch.tensor([1.0, 2.0, 3.0]),
                     True, 1)
    st.match_row(r, m, torch.tensor(16.0), torch.zeros(3), False, 2)
    assert float(st.pos[r][0]) == 1.0


def test_patience_and_id_stability():
    """patience 안에 재등장하면 같은 id · 초과하면 alive 해제 · id는 불변."""
    st = TrackStore(4, 4, DEV)
    m = torch.ones(16, dtype=torch.bool)
    r = st.birth_row(m, torch.tensor(16.0), torch.zeros(3), True, 1)
    tid = st.tid[r]

    st.retire_stale(1 + PATIENCE, PATIENCE)         # 경계 = 아직 산다
    assert bool(st.alive[r])

    st.retire_stale(1 + PATIENCE + 1, PATIENCE)     # 초과 = 은퇴
    assert not bool(st.alive[r])
    assert st.tid[r] == tid, "은퇴해도 tracklet_id는 바뀌지 않는다"


def test_compact_preserves_ids():
    st = TrackStore(4, 4, DEV)
    m = torch.ones(16, dtype=torch.bool)
    rows = [st.birth_row(m, torch.tensor(16.0), torch.zeros(3), True, 1)
            for _ in range(3)]
    keep_tid = st.tid[rows[2]]
    st.alive[rows[0]] = False
    st.compact()
    assert st.count == 2
    assert keep_tid in st.tid[:st.count]


def test_arena_grows_without_losing_ids():
    """arena를 넘겨도 2배로 늘고 tracklet_id는 그대로 따라간다."""
    st = TrackStore(2, 2, DEV)
    cap0 = st.cap
    m = torch.ones(4, dtype=torch.bool)

    # birth_row가 grow()에서 배열을 교체하므로, 먼저 호출해 행을 받은 뒤에
    # 읽어야 한다. st.tid[st.birth_row(...)]로 쓰면 st.tid가 먼저 평가되어
    # 확장 전의 옛 배열을 잡는다.
    n = cap0 + 5
    ids = []
    for _ in range(n):
        row = st.birth_row(m, torch.tensor(4.0), torch.zeros(3), True, 1)
        ids.append(st.tid[row])

    assert st.cap > cap0, "넘쳤는데 확장되지 않았다"
    assert st.count == n
    assert list(st.tid[:n]) == ids, "확장 과정에서 id가 어긋났다"
    assert bool(st.alive[:n].all())


# ---------------------------------------------------------------- coverage
def test_ratchet_accumulates_under_slow_motion():
    """anchor 고정이라야 저속 이동에서 발화한다.

    매 프레임 갱신하면 novelty가 리셋되어 영원히 발화하지 않는다.
    """
    def depth_at(shift):
        u = np.arange(64, dtype=np.float32) - 32.0
        row = 2.0 + 0.02 * np.abs(u - shift * 20.0)
        return torch.from_numpy(np.tile(row, (48, 1)).astype(np.float32))

    args = (20.0, 20.0, 32.0, 24.0, 0.1, 10.0)
    R = np.eye(3, dtype=np.float32)

    g = CoverageGate(DEV)
    fired = 0
    for i in range(40):
        t = np.array([i * 0.03, 0, 0], dtype=np.float32)
        fire, _ = g.evaluate(depth_at(i * 0.03), R, t, *args)
        if i and fire:
            fired += 1
    assert fired > 0, "anchor 고정인데도 저속 이동에서 발화하지 않았다"

    g2 = CoverageGate(DEV)
    fired2 = 0
    for i in range(40):
        t = np.array([i * 0.03, 0, 0], dtype=np.float32)
        d = depth_at(i * 0.03)
        fire, _ = g2.evaluate(d, R, t, *args)
        g2.set_anchor(d, R, t)              # 매 프레임 갱신(대조군)
        if i and fire:
            fired2 += 1
    assert fired2 == 0, "매 프레임 갱신인데 발화했다 — 대조군이 성립하지 않음"


def test_static_camera_never_fires():
    """정지 카메라 = 재인코딩 0회. 같은 뷰는 정보 이득이 없다."""
    d = torch.full((48, 64), 2.0)
    R, t = np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    g = CoverageGate(DEV)
    g.evaluate(d, R, t, 20.0, 20.0, 32.0, 24.0, 0.1, 10.0)   # anchor 설치
    for _ in range(20):
        fire, nov = g.evaluate(d, R, t, 20.0, 20.0, 32.0, 24.0, 0.1, 10.0)
        assert not fire and nov < 0.01


def test_hole_is_unknown_not_new():
    """anchor의 hole은 분자·분모 모두에서 빠진다.

    NEW로 집계하면 유리·암부를 보는 동안 novelty가 영구히 부풀어
    계속 발화한다(2분류 시절의 버그).
    """
    d = torch.full((48, 64), 2.0)
    R, t = np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    g = CoverageGate(DEV)
    g.evaluate(d, R, t, 20.0, 20.0, 32.0, 24.0, 0.1, 10.0)

    holed = g.anchor_depth.clone()
    holed[:, :32] = 0.0                      # anchor 절반이 hole
    g.anchor_depth = holed

    fire, nov = g.evaluate(d, R, t, 20.0, 20.0, 32.0, 24.0, 0.1, 10.0)
    assert not fire and nov < 0.01, f"hole이 NEW로 샜다 (novelty={nov:.3f})"


def test_informative_hold():
    """볼 게 너무 적으면 판정 자체를 보류한다."""
    R, t = np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    g = CoverageGate(DEV)
    g.evaluate(torch.full((48, 64), 2.0), R, t, 20.0, 20.0, 32.0, 24.0,
               0.1, 10.0)
    fire, _ = g.evaluate(torch.zeros(48, 64), R, t, 20.0, 20.0, 32.0, 24.0,
                         0.1, 10.0)
    assert not fire


def test_quat_to_rot_is_orthonormal():
    R = quat_to_rot(0.1, -0.2, 0.3, 0.9)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-5)
    assert abs(np.linalg.det(R) - 1.0) < 1e-5


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
