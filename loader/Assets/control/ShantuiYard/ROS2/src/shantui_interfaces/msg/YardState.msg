# 100 Hz. Rear axle in a right-handed map frame, x = Unity X, y = Unity Z.
builtin_interfaces/Time stamp
uint64 tick
float64 x
float64 y
float64 yaw
float64 gamma
float64 speed
float64 wheel_speed
# Signed strokes in m and calibrated axial forces in N.
float64 lift
float64 curl
float64 split
float64 left_n
float64 right_n
float64 curl_n
float64 lip_height
float64 heel_height
float64 reach
# Five lateral samples of range to the toe from the cutting edge, -1 for invalid.
float64[5] scan
float64 hopper_kg
float64 free_height
string hopper_id
bool enabled
bool clear
bool valid
bool stop
# Time of the most recent obstacle observation, on the same 100 Hz clock.
uint64 obstacle_tick
ObstacleTrack[] obstacles
# Only present on fresh face scans. Never carry a profile over to the next tick.
uint64 face_tick
string face_source
PileSlice[<=64] profile
# Independent receiver scales. Only the current receiver has measured free_height.
bool scales_ready
float64 h03_kg
float64 h04_kg
