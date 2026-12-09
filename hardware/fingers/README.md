# Finger extensions (3D-print files)

Print files for the finger extensions of the Franka Hand used in the thesis
"Trajectory Planning for Tomato Truss Picking in Confined Spaces".

| Extension | STL (millimetres) | 3MF (metres) | Part length |
|---|---|---|---|
| 5 cm  | `finger_extension_5cm.stl`  | `finger_extension_5cm.3mf`  | 100 mm |
| 10 cm | `finger_extension_10cm.stl` | `finger_extension_10cm.3mf` | 150 mm |

Both formats hold the same part; the STL files were converted from the 3MF files and are closed meshes.
Print two of each (left and right finger).

The collision model of the extension is set by `finger_extension_m` in
`src/franka_ros_vine_tomato/franka_description/robots/common/franka_hand.xacro`; launch with
`finger_extension_m:=0.05 tcp_xyz:="0 0 0.1534"` (5 cm) or `finger_extension_m:=0.10 tcp_xyz:="0 0 0.2034"` (10 cm).
