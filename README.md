# meridian_geotracker

Geometry Tracker: joins per-frame 3D instances with their embeddings, maintains live tracklets incrementally, and publishes a full snapshot of all live tracklets every frame. `tracklet_id` is persistent across snapshots within the session.

## I/O

| Topic | Type | Direction |
| --- | --- | --- |
| /instance_3d_set | meridian_msgs/Instance3DSet | sub |
| /instance_embedding_set | meridian_msgs/InstanceEmbeddingSet | sub |
| /tracklet_set | meridian_msgs/TrackletSet | pub |

## Parameters

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| match_max_dist | double | 0.5 | Max centroid distance (m) to extend a live tracklet |
| max_observations | int | 10 | Retained observations per tracklet (oldest dropped) |
| max_missed_frames | int | 10 | Frames without a match before a tracklet is pruned |

## Run

```
ros2 run meridian_geotracker geotracker_node
```
