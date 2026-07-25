import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import numpy as np
from collections import deque, OrderedDict

from meridian_msgs.msg import (
    Instance3DSet,
    InstanceEmbeddingSet,
    EmbeddedTrackletSet,
    EmbeddedTracklet,
    TrackletGeometry,
    TrackletSemantics,
    SegmentRef,
)
from geometry_msgs.msg import Point, Vector3

# Cap on the per-key join buffers; oldest entries are dropped past this.
BUFFER_LIMIT = 200


class GeoTracker(Node):

    def __init__(self):
        super().__init__('meridian_geotracker')

        self.window_size = int(self.declare_parameter('window_size', 10).value)
        self.window_stride = int(self.declare_parameter('window_stride', 5).value)
        self.match_max_dist = float(self.declare_parameter('match_max_dist', 0.5).value)

        default_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Join buffers keyed by (sec, nanosec); insertion-ordered for oldest-drop.
        self.inst_buf = OrderedDict()
        self.emb_buf = OrderedDict()

        # Only the most recent window_size joined frames are ever needed.
        self.frames = deque(maxlen=self.window_size)
        self.joined_count = 0

        self.tracklet_counter = 0
        self.window_id = 0

        self.create_subscription(
            Instance3DSet, '/instance_3d_set', self.on_instances, default_qos)
        self.create_subscription(
            InstanceEmbeddingSet, '/instance_embedding_set', self.on_embeddings, default_qos)
        self.pub = self.create_publisher(
            EmbeddedTrackletSet, '/embedded_tracklet_set', default_qos)

        self.get_logger().info(
            'meridian_geotracker up: window_size=%d window_stride=%d match_max_dist=%.3f'
            % (self.window_size, self.window_stride, self.match_max_dist))

    def on_instances(self, msg):
        key = (msg.timestamp.sec, msg.timestamp.nanosec)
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
        self.frames.append(frame)
        self.joined_count += 1

        if self.joined_count % self.window_stride == 0:
            self._rebuild_and_publish()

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

        # Observations only for segment_ids present in BOTH; geometry order.
        observations = []
        for inst in inst_msg.instances:
            if inst.segment_id in emb_map:
                observations.append({
                    'segment_id': inst.segment_id,
                    'instance': inst,
                    'embedding': emb_map[inst.segment_id],
                    'timestamp': inst_msg.timestamp,
                    'model_id': emb_msg.embedding_model_id,
                    'dim': dim,
                })

        return {'timestamp': inst_msg.timestamp, 'observations': observations}

    def _rebuild_and_publish(self):
        window = list(self.frames)
        chains = self._build_chains(window)

        self.window_id += 1
        msg = EmbeddedTrackletSet()
        msg.window_id = self.window_id
        msg.t_start, msg.t_end = self._window_span(window)
        msg.tracklets = [self._make_tracklet(ch) for ch in chains]

        self.pub.publish(msg)
        self.get_logger().info(
            'window %d published: frames=%d tracklets=%d'
            % (self.window_id, len(window), len(msg.tracklets)))

    def _build_chains(self, window):
        # Each chain is a list of observations, oldest first. Geometry-only
        # greedy one-to-one matching per frame; embeddings are never used here.
        chains = []
        for frame in window:
            obss = frame['observations']
            if not obss:
                continue
            if not chains:
                for obs in obss:
                    chains.append([obs])
                continue

            pairs = []
            for ci, ch in enumerate(chains):
                c_last = self._centroid(ch[-1])
                for oi, obs in enumerate(obss):
                    d = float(np.linalg.norm(c_last - self._centroid(obs)))
                    if d <= self.match_max_dist:
                        pairs.append((d, ci, oi))
            pairs.sort(key=lambda p: p[0])

            used_chain = set()
            used_obs = set()
            for d, ci, oi in pairs:
                if ci in used_chain or oi in used_obs:
                    continue
                chains[ci].append(obss[oi])
                used_chain.add(ci)
                used_obs.add(oi)

            for oi, obs in enumerate(obss):
                if oi not in used_obs:
                    chains.append([obs])
        return chains

    def _centroid(self, obs):
        c = obs['instance'].center_world_m
        return np.array([c.x, c.y, c.z])

    def _window_span(self, window):
        stamps = [f['timestamp'] for f in window]
        t_start = min(stamps, key=lambda t: (t.sec, t.nanosec))
        t_end = max(stamps, key=lambda t: (t.sec, t.nanosec))
        return t_start, t_end

    def _make_tracklet(self, chain):
        et = EmbeddedTracklet()
        et.tracklet_id = self.tracklet_counter
        self.tracklet_counter += 1

        et.source_segments = [
            SegmentRef(timestamp=o['timestamp'], segment_id=o['segment_id'])
            for o in chain
        ]
        et.first_seen = chain[0]['timestamp']
        et.last_seen = chain[-1]['timestamp']

        et.geometry = self._make_geometry(chain)
        et.semantics = self._make_semantics(chain)
        return et

    def _make_geometry(self, chain):
        geo = TrackletGeometry()
        geo.point_clouds_world_m = [o['instance'].points_world_m for o in chain]

        centroids = np.array([self._centroid(o) for o in chain])
        center = centroids.mean(axis=0)
        geo.center_world_m = Point(x=float(center[0]), y=float(center[1]), z=float(center[2]))

        # Union of per-observation AABBs; each AABB is center +/- extent/2.
        mins = []
        maxs = []
        for o in chain:
            c = self._centroid(o)
            e = o['instance'].extent_world_m
            half = np.array([e.x, e.y, e.z]) / 2.0
            mins.append(c - half)
            maxs.append(c + half)
        ext = np.max(maxs, axis=0) - np.min(mins, axis=0)
        geo.extent_world_m = Vector3(x=float(ext[0]), y=float(ext[1]), z=float(ext[2]))
        return geo

    def _make_semantics(self, chain):
        sem = TrackletSemantics()
        sem.embedding_model_id = chain[0]['model_id']
        sem.embedding_dim = int(chain[0]['dim'])

        rows = np.array([o['embedding'] for o in chain], dtype=np.float32)
        sem.embeddings = rows.reshape(-1).tolist()

        mean_row = rows.mean(axis=0)
        norm = float(np.linalg.norm(mean_row))
        if norm > 0.0:
            mean_row = mean_row / norm
        sem.has_embedding_summary = True
        sem.embedding_summary = mean_row.astype(np.float32).tolist()
        return sem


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
