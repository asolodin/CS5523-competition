FROM vespaengine/vespa:8.781.11

USER root
RUN dnf -y install 'dnf-command(config-manager)' \
    && dnf config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo \
    && dnf -y install "$(rpm -q --queryformat '%{NAME}-cuda-%{VERSION}' vespa-onnxruntime)" \
    && dnf clean all
USER vespa
