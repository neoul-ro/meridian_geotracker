import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import numpy as np
from collections import deque, OrderedDict

from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2

from meridian_msgs.msg import (
    Instance3DSet,
    InstanceEmbeddingSet,
    Tracklet,
    TrackletSet,
)

# Cap on the per-key join buffers; oldest entries are dropped past this.
BUFFER_LIMIT = 200


class GeoTracker(Node):
    # Incremental tracker: live tracklets are extended frame by frame and a
    # full snapshot is published per frame. tracklet_id is persistent across
    # snapshots within the session.

    def __init__(self):
        super().__init__('meridian_geotracker')

        self.match_max_dist = float(self.declare_parameter('match_max_dist', 0.5).value)
        self.max_observations = int(self.declare_parameter('max_observations', 10).value)
        self.max_missed_frames = int(self.declare_parameter('max_missed_frames', 10).value)

        default_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Join buffers keyed by (sec, nanosec); insertion-ordered for oldest-drop.
        self.inst_buf = OrderedDict()
        self.emb_buf = OrderedDict()

        # Live tracklets: tracklet_id -> {'obs': deque, 'last_seen': frame_index}
        self.tracklets = OrderedDict()
        self.next_tracklet_id = 1
        self.frame_index = 0
        self.world_frame_id = ''

        self.create_subscription(
            Instance3DSet, '/instance_3d_set', self.on_instances, default_qos)
        self.create_subscription(
            InstanceEmbeddingSet, '/instance_embedding_set', self.on_embeddings, default_qos)
        self.pub = self.create_publisher(
            TrackletSet, '/tracklet_set', default_qos)

        self.get_logger().info(
            'meridian_geotracker up: match_max_dist=%.3f max_observations=%d '
            'max_missed_frames=%d'
            % (self.match_max_dist, self.max_observations, self.max_missed_frames))

    def on_instances(self, msg):
        key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        self.inst_buf[key] = msg
        self._bound(self.inst_buf)
        self._try_join(key)

    def on_embeddings(self, msg):
        key = (msg.timestamp.sec, msg.timestamp.nanosec)
        self.emb_buf[key] = msg
        self._bound(self.emb_buf)
        self._try_join(key)

    def _bound(self, buf):
        while len(buf) > BUFFER_LIMIT:
            buf.popitem(last=False)

    def _try_join(self, key):
        if key not in self.inst_buf or key not in self.emb_buf:
            return
        inst_msg = self.inst_buf.pop(key)
        emb_msg = self.emb_buf.pop(key)

        frame = self._build_joined_frame(inst_msg, emb_msg)
        self._update_tracklets(frame)
        self._publish(frame)

    def _build_joined_frame(self, inst_msg, emb_msg):
        # Map segment_id -> embedding row for segments present in the embedding set.
        seg_ids = list(emb_msg.segment_ids)
        dim = int(emb_msg.embedding_dim)
        flat = np.asarray(emb_msg.embeddings, dtype=np.float32)
        emb_map = {}
        if dim > 0 and flat.size == len(seg_ids) * dim and len(seg_ids) > 0:
            mat = flat.reshape(len(seg_ids), dim)
            for i, sid in enumerate(seg_ids):
                emb_map[sid] = mat[i]

        # Observations only for segment_ids present in BOTH; instance order.
        observations = []
        for seg_id, cloud in zip(inst_msg.segment_ids, inst_msg.instance_points):
            if seg_id in emb_map:
                if cloud.header.frame_id:
                    self.world_frame_id = cloud.header.frame_id
                observations.append({
                    'segment_id': seg_id,
                    'cloud': cloud,
                    'centroid': self._cloud_centroid(cloud),
                    'embedding': emb_map[seg_id],
                    'timestamp': inst_msg.header.stamp,
                })

        return {'timestamp': inst_msg.header.stamp, 'observations': observations}

    def _cloud_points(self, cloud):
        pts = np.asarray(
            point_cloud2.read_points_numpy(cloud, field_names=('x', 'y', 'z')),
            dtype=np.float32)
        if pts.size == 0:
            return np.zeros((0, 3), dtype=np.float32)
        return pts.reshape(-1, 3)

    def _cloud_centroid(self, cloud):
        pts = self._cloud_points(cloud)
        if pts.shape[0] == 0:
            return np.zeros(3, dtype=np.float32)
        return pts.mean(axis=0)

    def _update_tracklets(self, frame):
        # Greedy one-to-one matching between live tracklets and this frame's
        # observations; geometry only, embeddings are never used here.
        obss = frame['observations']

        pairs = []
        for tid, tr in self.tracklets.items():
            c_last = tr['obs'][-1]['centroid']
            for oi, obs in enumerate(obss):
                d = float(np.linalg.norm(c_last - obs['centroid']))
                if d <= self.match_max_dist:
                    pairs.append((d, tid, oi))
        pairs.sort(key=lambda p: p[0])

        used_tid = set()
        used_obs = set()
        for d, tid, oi in pairs:
            if tid in used_tid or oi in used_obs:
                continue
            self.tracklets[tid]['obs'].append(obss[oi])
            self.tracklets[tid]['last_seen'] = self.frame_index
            used_tid.add(tid)
            used_obs.add(oi)

        # Unmatched observations start new tracklets (conservative split).
        for oi, obs in enumerate(obss):
            if oi in used_obs:
                continue
            tid = self.next_tracklet_id
            self.next_tracklet_id += 1
            self.tracklets[tid] = {
                'obs': deque([obs], maxlen=self.max_observations),
                'last_seen': self.frame_index,
            }

        # Prune tracklets not seen recently.
        stale = [tid for tid, tr in self.tracklets.items()
                 if self.frame_index - tr['last_seen'] >= self.max_missed_frames]
        for tid in stale:
            del self.tracklets[tid]

        self.frame_index += 1

    def _publish(self, frame):
        msg = TrackletSet()
        msg.header.stamp = frame['timestamp']
        msg.header.frame_id = self.world_frame_id
        msg.tracklets = [self._make_tracklet(tid, tr)
                         for tid, tr in self.tracklets.items()]

        self.pub.publish(msg)
        self.get_logger().info(
            'frame %d published: tracklets=%d' % (self.frame_index, len(msg.tracklets)),
            throttle_duration_sec=5.0)

    def _make_tracklet(self, tid, tr):
        out = Tracklet()
        out.tracklet_id = tid

        chain = list(tr['obs'])

        # Merge every retained observation cloud into one; header.stamp is the
        # latest contributing capture time.
        chunks = [self._cloud_points(o['cloud']) for o in chain]
        merged = np.concatenate(chunks) if chunks else np.zeros((0, 3), dtype=np.float32)
        header = PointCloud2().header
        header.stamp = chain[-1]['timestamp']
        header.frame_id = self.world_frame_id
        out.tracklet_geometry = point_cloud2.create_cloud_xyz32(
            header, merged.astype(np.float32))

        rows = np.array([o['embedding'] for o in chain], dtype=np.float32)
        mean_row = rows.mean(axis=0)
        norm = float(np.linalg.norm(mean_row))
        if norm > 0.0:
            mean_row = mean_row / norm
        out.tracklet_semantics = mean_row.astype(np.float32).tolist()
        return out


def main(args=None):
    rclpy.init(args=args)
    node = GeoTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
