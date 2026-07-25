# meridian_geotracker

Geometry Tracker: joins per-frame 3D instances with their embeddings, maintains a rolling N-frame window, and publishes a full snapshot of geometry-only tracklets.

## I/O

| Topic | Type | Direction |
| --- | --- | --- |
| /instance_3d_set | meridian_msgs/Instance3DSet | sub |
| /instance_embedding_set | meridian_msgs/InstanceEmbeddingSet | sub |
| /embedded_tracklet_set | meridian_msgs/EmbeddedTrackletSet | pub |

## Parameters

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| window_size | int | 10 | Max joined frames per rolling window |
| window_stride | int | 5 | Rebuild/publish every N joined frames |
| match_max_dist | double | 0.5 | Max centroid distance (m) to extend a chain |

## Run

```
ros2 run meridian_geotracker geotracker_node
```
