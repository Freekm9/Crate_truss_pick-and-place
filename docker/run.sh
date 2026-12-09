#!/bin/bash
# Start the thesis container with the workspace mounted from the host.
# Run from the repository root:  ./docker/run.sh
# Host network (ROS + robot FCI), /dev (RealSense cameras over USB), X11 (RViz, Gazebo, rqt).
set -e
xhost +local:root > /dev/null 2>&1 || true
docker run -it --rm \
    --net=host --privileged \
    -v /dev:/dev --device /dev/dri:/dev/dri \
    -e DISPLAY -e QT_X11_NO_MITSHM=1 -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v "$(pwd)":/root/Crate_truss_pick-and-place \
    --name crate_truss \
    crate_truss_pick_and_place "$@"
