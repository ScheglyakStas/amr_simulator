# syntax=docker/dockerfile:1
# AMR swarm demo image: ROS 2 Lyrical + the built workspace, on top of NVIDIA's Isaac Sim 6.3 container
# (Ubuntu 26.04, system Python 3.14). Isaac Sim's Python is 3.12, so it uses its bundled ROS 2 Lyrical plus a
# Python 3.12 build of the interfaces in install_isaac/, the same as a native install (see sim/isaac_python.sh).
#
# Build from the repository root (./install.sh does this for you):
#   full (Isaac Sim, RTX GPU):  docker build -f docker/Dockerfile -t amr-simulator:isaac .
#   mock only (no GPU needed):  docker build -f docker/Dockerfile -t amr-simulator:mock \
#                                 --build-arg BASE_IMAGE=ros:lyrical-ros-base --build-arg APP_USER=ubuntu --build-arg FLAVOR=mock .
ARG BASE_IMAGE=nvcr.io/nvidia/isaac-sim:6.3.0
FROM ${BASE_IMAGE}

ARG APP_USER=isaac-sim
ARG FLAVOR=isaac
ARG ROS_APT_SOURCE_VERSION=1.3.0
LABEL org.opencontainers.image.title="amr-simulator" amr_simulator.flavor="${FLAVOR}"

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8

# ROS 2 Lyrical (the apt source is already set up in the ros:lyrical images) and the Python packages of the demo
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl procps \
 && if [[ ! -d /opt/ros/lyrical ]]; then \
        codename="$(. /etc/os-release && echo "$VERSION_CODENAME")" \
     && curl -fsSL -o /tmp/ros2-apt-source.deb \
        "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.${codename}_all.deb" \
     && apt-get install -y /tmp/ros2-apt-source.deb && rm /tmp/ros2-apt-source.deb \
     && apt-get update; \
    fi \
 && apt-get install -y --no-install-recommends \
        ros-lyrical-ros-base ros-lyrical-rosidl-default-generators ros-lyrical-launch-ros \
        build-essential cmake python3-colcon-common-extensions \
        python3-numpy python3-yaml python3-pyqt5 python3-matplotlib python3-pytest \
        libxkbcommon-x11-0 libxcb-xinerama0 libxcb-cursor0 x11-xserver-utils \
 && rm -rf /var/lib/apt/lists/*

ENV ROS_DISTRO=lyrical \
    ISAACSIM_PATH=/isaac-sim \
    AMR_SWARM_WS=/opt/amr_simulator \
    QT_X11_NO_MITSHM=1 \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp

# Kit's caches (shaders, assets, compute kernels) live in named volumes (see docker/run.sh): create the mount points
# here so new volumes inherit the user's ownership
RUN if [[ "${FLAVOR}" == isaac ]]; then \
        install -d -o "${APP_USER}" -g "${APP_USER}" /isaac-sim/kit/cache /isaac-sim/.cache /isaac-sim/.nv/ComputeCache \
            /isaac-sim/.local/share/ov/data /isaac-sim/.nvidia-omniverse/logs; \
    fi \
 && install -d -o "${APP_USER}" -g "${APP_USER}" /opt/amr_simulator

WORKDIR /opt/amr_simulator
COPY --chown=${APP_USER}:${APP_USER} . .
USER ${APP_USER}
RUN source /opt/ros/lyrical/setup.bash \
 && colcon build --symlink-install --event-handlers console_cohesion- \
 && touch install/.run_demo_built \
 && if [[ "${FLAVOR}" == isaac ]]; then sim/isaac_python.sh --build-only; fi \
 && python3 -m pytest -p no:cacheprovider

ENTRYPOINT ["/opt/amr_simulator/docker/entrypoint.sh"]
CMD ["./run_demo.sh", "--help"]
