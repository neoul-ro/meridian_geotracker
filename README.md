# meridian_geotracker

Meridian 파이프라인의 **Geometric Tracker**입니다.

FastSAM은 프레임마다 처음부터 다시 분할하므로, 1번 프레임의 3번 마스크와
2번 프레임의 3번 마스크는 아무 관계가 없습니다. 이 노드는 두 프레임의 검출을
짝지어 **같은 물체에 같은 `tracklet_id`를 물려줍니다.**

동시에 **CLIP을 다시 돌려야 할 시점**(keyframe)을 판정합니다.

```
/segment_image  (라벨맵)     ┐
/instance_3d_set (3D 인스턴스) ┼─→  geotracker_node  ─→  /tracklet_set
/depth, /info, /pose         ┘        (coverage gate)
```

---

## 무엇을 하는가

프레임마다 모든 (검출 × 기존 tracklet) 쌍의 점수를 GPU에서 한 번에 만들고,
확실한 것부터 1:1로 확정합니다.

```
inter  = 마스크 교집합 픽셀 수      (이진 내적)
IoU    = inter / union
d      = 월드 중심 사이 거리
cen    = max(0, 1 − d / 0.3)
w      = sigmoid((면적 − a0) / s)   큰 물체는 마스크를, 작은 물체는 3D 거리를 믿는다
fused  = w·(1 + IoU) + (1 − w)·cen

거리가 30cm를 넘으면 fused = −1  (하드 비토)
fused < tau 면 매칭하지 않고 새 id를 발급한다 (birth)
```

짝을 못 찾은 tracklet은 즉시 지우지 않고 `patience` 프레임까지 기다립니다.
FastSAM이 한두 프레임 놓쳤다 다시 찾는 깜빡임을 잇기 위해서입니다.

**재등장 연결·가림 판정·위치 예측은 하지 않습니다.** 프론트엔드가 추측하면
뒷단(Data Association)이 받는 증거가 오염되기 때문입니다.

---

## 설치

### 의존

| | 설치 |
|---|---|
| ROS 2 Humble | — |
| `meridian_msgs` | [neoul-ro/meridian_msgs](https://github.com/neoul-ro/meridian_msgs) |
| numpy, scipy | `rosdep`으로 설치됨 |
| **PyTorch (CUDA)** | **rosdep 키가 없어 직접 설치해야 합니다** |

PyTorch는 플랫폼마다 설치 방법이 다릅니다.

- 데스크톱: <https://pytorch.org/get-started/locally/>
- Jetson: NVIDIA가 제공하는 JetPack용 휠을 쓰십시오. pip 기본 휠은 동작하지 않습니다.

CPU에서도 돌아가지만 (`device:=cpu`) 실시간은 나오지 않습니다.

### 빌드

```bash
cd ~/ros2_ws/src
git clone https://github.com/neoul-ro/meridian_msgs.git
git clone https://github.com/neoul-ro/meridian_geotracker.git

cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select meridian_msgs meridian_geotracker
source install/setup.bash
```

> `--symlink-install`은 setuptools 80 이상에서 실패합니다. 그냥 빌드하고,
> **코드를 고치면 반드시 다시 빌드하십시오.** `install/`은 복사본입니다.

---

## 실행

```bash
ros2 launch meridian_geotracker geotracker.launch.py
```

토픽 이름이 다르면 인자로 넘깁니다.

```bash
ros2 launch meridian_geotracker geotracker.launch.py \
  depth_topic:=/camera/camera/aligned_depth_to_color/image_raw \
  camera_info_topic:=/camera/camera/aligned_depth_to_color/camera_info
```

---

## 토픽

### 입력

| 토픽 | 타입 | 설명 |
|---|---|---|
| `/segment_image` | `sensor_msgs/Image` (`mono8`) | 인스턴스 라벨맵. 0은 배경 |
| `/instance_3d_set` | `meridian_msgs/Instance3DSet` | 인스턴스별 점 구름과 월드 중심 |
| `/camera/depth` | `sensor_msgs/Image` | `16UC1` 또는 `32FC1`. coverage 전용 |
| `/camera/info` | `sensor_msgs/CameraInfo` | coverage 전용 |
| `/pose` | `geometry_msgs/PoseWithCovarianceStamped` | `world_T_camera`. 없으면 단위행렬 |

`/segment_image`와 `/instance_3d_set`은 **같은 stamp**여야 짝지어집니다.
둘 다 SAM의 헤더를 물려받으므로 근사 매칭이 필요 없습니다.

### 출력

| 토픽 | 타입 |
|---|---|
| `/tracklet_set` | `meridian_msgs/TrackletSet` |

매 프레임 그 시점에 관측된 tracklet 전체를 내보냅니다.

| 필드 | 설명 |
|---|---|
| `tracklet_id` | 1부터 단조 증가. **재사용하지 않습니다** |
| `tracklet_geometry` | 월드 좌표 점 구름 (`x y z rgb`) |
| `tracklet_semantics` | CLIP embedding. **현재 비어 있습니다** (CLIP 노드 미구축) |
| `geometry_quality` | 유효 depth 픽셀 / 마스크 픽셀 |
| `depth_fraction` | 점 수 / 마스크 픽셀 |
| `margin` | 점수 1등 − 2등. 작을수록 애매한 매칭. **birth는 −1** |

> 배열 순서는 내부 저장 순서라 `tracklet_id` 순이 아닙니다.
> 순서에 의존하지 말고 `tracklet_id`로 찾으십시오.

---

## 파라미터

### 매칭

| 이름 | 기본값 | 설명 |
|---|---:|---|
| `veto_m` | 0.3 | 월드 중심이 이보다 멀면 무조건 기각 (m) |
| `tau` | 0.05 | 융합 점수가 이 미만이면 매칭하지 않음 |
| `patience` | 5 | 안 보이는 tracklet을 몇 프레임까지 살려둘지 |
| `s` | 4096 | `w` 시그모이드의 폭 |
| `assign_mode` | `greedy` | `greedy` 또는 `hungarian` |
| `device` | `cuda` | `cuda` 또는 `cpu` |

> `a0`(면적 앵커, 9345)는 **192×256 라벨맵에서 실측한 값**입니다.
> 라벨맵 격자가 바뀌면 다시 재야 합니다.
>
> 제약: `a0 / s ≤ ln((1 − tau) / tau)`.
> 깊이를 못 얻은 물체가 IoU만으로 살아남을 수 있어야 하기 때문입니다.

### keyframe 게이트

| 이름 | 기본값 | 설명 |
|---|---:|---|
| `coverage_tau` | 0.20 | 시야의 이만큼이 새로우면 발화 |
| `kf_min_gap` | 5 | 발화 사이 최소 간격 (프레임) |
| `birth_min_age` | 10 | 이만큼 연속 생존해야 CLIP 대상 |
| `birth_gap` | 10 | birth 게이트 발화 사이 최소 간격 |
| `coverage_rebirth` | `true` | 아래 참고 |

#### `coverage_rebirth`

coverage가 발화하면 그 프레임의 **가시 tracklet 전부에 새 `tracklet_id`를
발급**합니다. 새 번호 자체가 "CLIP을 다시 돌려라"는 신호가 되므로,
별도의 요청 토픽 없이 `/tracklet_set` 하나로 전달됩니다.

마스크와 위치는 그대로 두므로 다음 프레임 매칭은 끊기지 않습니다.
바뀌는 것은 이름뿐입니다.

> **원래 설계와 다른 지점입니다.** 원 설계에서 coverage는 *"뷰가 바뀌어도 같은
> 물체"* 라는 전제 위에서 **물체 하나당 여러 시점의 embedding을 쌓는** 경로입니다.
> 번호를 새로 주면 시점마다 다른 물체가 되어 그 누적은 성립하지 않습니다.
>
> 켜져 있으면 기동 로그에 표시되고, `coverage_rebirth:=false`로 끄면
> 원 설계대로 동작합니다.

### 토픽 이름

`segment_topic` `instance_topic` `tracklet_topic` `depth_topic`
`camera_info_topic` `pose_topic` `depth_scale_m` `verbose`

---

## 테스트

설계 상수와 **기각된 선택**을 함께 잠급니다. 예전에 시도했다 버린 설계가
슬그머니 돌아오는 것을 막기 위해서입니다.

```bash
colcon test --packages-select meridian_geotracker
```

또는 직접:

```bash
python3 -m pytest test/test_tracker_canon.py -q
```

---

## 측정 (uHumans2 office · 8,307프레임 · 20fps)

| | 트래커 끔 | 트래커 켬 |
|---|---:|---:|
| seg 검출 총합 | 249,890 | 248,392 |
| **번호(id) 총 개수** | **249,890** | **15,369** |

**16.3배 감소.** 검출의 93.8%가 기존 번호에 붙습니다.

| patience | id 총수 | 번호 수명 |
|---:|---:|---:|
| 5 | 5,481 | 0.77초 |
| 20 | 4,082 | 1.03초 |
| 30 | 3,865 | 1.09초 |

`patience`를 6배 올려도 수명은 1.09초가 한계입니다. 남은 실패의 절반가량은
FastSAM이 프레임마다 다르게 분할해서 생기며, 트래커 설정으로는 손댈 수 없습니다.

---

## 라이선스

Apache-2.0
