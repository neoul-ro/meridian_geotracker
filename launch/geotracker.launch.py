"""Geometric Tracker 단독 실행.

SAM과 instance_builder가 이미 떠 있다고 가정한다. 셋을 한 번에 띄우려면
meridian_seg의 seg.launch.py에 with_geotracker를 붙이는 편이 낫다.

    ros2 launch meridian_geotracker geotracker.launch.py
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# 문서에서 "확정"으로 표시된 값들. 바꿀 일이 거의 없지만 ablation을 위해 연다.
VETO_M = "0.3"          # hard veto — 3D로 이보다 멀면 화면상 겹쳐도 기각
TAU = "0.05"            # admission 문턱
PATIENCE = "5"          # 소멸 유예(frame) — flicker bridge
BIRTH_MIN_AGE = "10"    # gate birth — 노이즈 검출 차단
BIRTH_GAP = "10"        # birth 발화 빈도 상한
COV_TAU = "0.20"        # coverage — novelty가 이 값을 넘으면 새 시점으로 본다
KF_MIN_GAP = "5"        # keyframe 발화 최소 간격

# w = sigmoid((area − a0) / s) · letterbox 49,152 기준 앵커
# a0/s = 2.28 ≤ ln19(2.944) — depth 없는 객체의 iou-only 매칭 생존 조건
A0 = "9345.0"           # 실측 letterbox 앵커 (0.75 Jacobian 예측은 기각)
S = "4096.0"            # = 원본 160²


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument(
            "segment_topic", default_value="/segment_image",
            description="SAM label map (mono8). 픽셀값이 segment_id다.",
        ),
        DeclareLaunchArgument(
            "instance_topic", default_value="/instance_3d_set",
            description="세그먼트별 world-frame cloud와 centroid.",
        ),
        DeclareLaunchArgument(
            "tracklet_topic", default_value="/tracklet_set",
            description="매 프레임 live tracklet full snapshot.",
        ),
        DeclareLaunchArgument(
            "depth_topic", default_value="/camera/depth",
            description="coverage 판정 전용. 없어도 추적은 계속된다.",
        ),
        DeclareLaunchArgument(
            "camera_info_topic", default_value="/camera/info",
            description="coverage의 재투영에 쓰는 intrinsics.",
        ),
        DeclareLaunchArgument(
            "pose_topic", default_value="/pose",
            description="world_T_camera. 없으면 항등으로 진행한다.",
        ),
        DeclareLaunchArgument("coverage_tau", default_value=COV_TAU),
        DeclareLaunchArgument("kf_min_gap", default_value=KF_MIN_GAP),
        DeclareLaunchArgument("depth_scale_m", default_value="0.001"),
        DeclareLaunchArgument(
            "device", default_value="cuda",
            description="점수 행렬 연산 장치. cuda가 없으면 자동으로 cpu.",
        ),
        DeclareLaunchArgument(
            "assign_mode", default_value="greedy",
            description="greedy가 정본. hungarian은 shadow A/B에서 기각(purity 하락).",
        ),
        DeclareLaunchArgument("veto_m", default_value=VETO_M),
        DeclareLaunchArgument("tau", default_value=TAU),
        DeclareLaunchArgument("patience", default_value=PATIENCE),
        DeclareLaunchArgument(
            "coverage_rebirth", default_value="true",
            description="coverage 게이트가 발화하면 그 프레임의 가시 tracklet을 "
                        "전부 birth로 취급해 새 id를 발급한다. 새 id 자체가 "
                        "CLIP 재인코딩 신호가 되므로 별도 토픽이 필요 없다. "
                        "대신 물체당 다중 시점 embedding 누적은 성립하지 않는다 "
                        "— 문서 설계와 다른 지점이다. false면 문서대로 동작한다."),
        DeclareLaunchArgument("birth_min_age", default_value=BIRTH_MIN_AGE),
        DeclareLaunchArgument("birth_gap", default_value=BIRTH_GAP),
        DeclareLaunchArgument("a0", default_value=A0),
        DeclareLaunchArgument("s", default_value=S),
        DeclareLaunchArgument(
            "verbose", default_value="false",
            description="프레임마다 검출·live·발급 수를 찍는다.",
        ),
    ]

    node = Node(
        package="meridian_geotracker",
        executable="geotracker_node",
        name="geotracker_node",
        output="screen",
        parameters=[{
            "segment_topic": LaunchConfiguration("segment_topic"),
            "instance_topic": LaunchConfiguration("instance_topic"),
            "tracklet_topic": LaunchConfiguration("tracklet_topic"),
            "depth_topic": LaunchConfiguration("depth_topic"),
            "camera_info_topic": LaunchConfiguration("camera_info_topic"),
            "pose_topic": LaunchConfiguration("pose_topic"),
            "coverage_tau": LaunchConfiguration("coverage_tau"),
            "kf_min_gap": LaunchConfiguration("kf_min_gap"),
            "depth_scale_m": LaunchConfiguration("depth_scale_m"),
            "device": LaunchConfiguration("device"),
            "assign_mode": LaunchConfiguration("assign_mode"),
            "veto_m": LaunchConfiguration("veto_m"),
            "tau": LaunchConfiguration("tau"),
            "patience": LaunchConfiguration("patience"),
            "coverage_rebirth": LaunchConfiguration("coverage_rebirth"),
            "birth_min_age": LaunchConfiguration("birth_min_age"),
            "birth_gap": LaunchConfiguration("birth_gap"),
            "a0": LaunchConfiguration("a0"),
            "s": LaunchConfiguration("s"),
            "verbose": LaunchConfiguration("verbose"),
        }],
    )

    return LaunchDescription([*args, node])
