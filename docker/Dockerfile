# Environment used for the thesis (Ubuntu 20.04, ROS Noetic, libfranka 0.9.1, PyTorch 1.12.1).
# Reconstructed from the hand-built image panda_claude_implementation (versions below are the ones
# installed there). The workspace itself is not copied in: clone the repo on the host and mount it,
# see docker/run.sh and the README.
#
#   docker build -t crate_truss_pick_and_place docker/
FROM osrf/ros:noetic-desktop-full

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

# --- system + ROS packages ------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        git cmake build-essential libeigen3-dev libpoco-dev \
        python3-pip python3-tk python3-catkin-tools \
        nano usbutils iputils-ping software-properties-common \
        ros-noetic-moveit \
        ros-noetic-moveit-commander \
        ros-noetic-moveit-ros-perception \
        ros-noetic-moveit-ros-visualization \
        ros-noetic-moveit-visual-tools \
        ros-noetic-moveit-planners-chomp \
        ros-noetic-chomp-motion-planner \
        ros-noetic-pilz-industrial-motion-planner \
        ros-noetic-pilz-robot-programming \
        ros-noetic-trac-ik-kinematics-plugin \
        ros-noetic-panda-moveit-config \
        ros-noetic-franka-description \
        ros-noetic-ros-controllers \
        ros-noetic-joint-trajectory-controller \
        ros-noetic-position-controllers \
        ros-noetic-combined-robot-hw \
        ros-noetic-boost-sml \
        ros-noetic-tf2-sensor-msgs \
        ros-noetic-pinocchio \
        ros-noetic-realsense2-camera \
        ros-noetic-librealsense2 \
    && rm -rf /var/lib/apt/lists/*

# --- libfranka 0.9.1 from source (the Panda's firmware needs this version) -------------------
RUN git clone --recursive --branch 0.9.1 https://github.com/frankaemika/libfranka.git /root/libfranka \
    && mkdir /root/libfranka/build && cd /root/libfranka/build \
    && cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF .. \
    && cmake --build . -j"$(nproc)" \
    && make install

# --- Python packages ------------------------------------------------------------------------
RUN pip3 install --no-cache-dir \
        torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1+cu113 \
        --extra-index-url https://download.pytorch.org/whl/cu113
RUN pip3 install --no-cache-dir \
        numpy==1.23.5 scipy==1.10.1 pandas==2.0.3 matplotlib==3.7.5 seaborn==0.13.2 \
        scikit-learn==1.3.2 opencv-python==4.13.0.92 pillow==10.4.0 tqdm==4.67.3 \
        numba==0.58.1 numpy-quaternion==2023.0.4 networkx==3.1 requests \
        pyrealsense2==2.55.1.6486 onnxruntime==1.10.0 gdown==5.2.1 \
        qpsolvers==4.8.2 quadprog==0.1.12 daqp==0.10.3 loop-rate-limiters==1.2.0
# Pink (used only for the Pink comparison) on top of ROS's pinocchio, so no pip pinocchio:
RUN pip3 install --no-cache-dir --no-deps pin-pink==3.1.0

# --- ROS environment ------------------------------------------------------------------------
RUN echo 'source /opt/ros/noetic/setup.bash' >> /root/.bashrc \
    && echo '[ -f /root/Crate_truss_pick-and-place/devel/setup.bash ] && source /root/Crate_truss_pick-and-place/devel/setup.bash' >> /root/.bashrc \
    && echo 'export ROS_MASTER_URI=http://localhost:11311' >> /root/.bashrc \
    && echo 'export ROS_HOSTNAME=localhost' >> /root/.bashrc

WORKDIR /root/Crate_truss_pick-and-place
CMD ["bash"]
