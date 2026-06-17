python3 /tmp/get-pip.py --user --break-system-packages
~/.local/bin/pip install --user --break-system-packages torch torchvision ultralytics opencv-python-headless
~/.local/bin/pip install --user --break-system-packages 'git+https://github.com/facebookresearch/detectron2.git'
~/.local/bin/pip install --user --break-system-packages wheel ninja setuptools
~/.local/bin/pip install --user --break-system-packages --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
