# Finger extensions (3D-print files)

Print files for the finger extensions of the Franka Hand used in the thesis
"Trajectory Planning for Tomato Truss Picking in Confined Spaces".

| File | Part length | Extension beyond stock fingertip |
|---|---|---|
| `finger_extension_5cm.3mf`  | 100 mm | 5 cm  |
| `finger_extension_10cm.3mf` | 150 mm | 10 cm |

Units in the files are metres. Print two of each (left and right finger).
The collision model of the extension is set by `finger_extension_m` in
`src/franka_ros_vine_tomato/franka_description/robots/common/franka_hand.xacro`.
