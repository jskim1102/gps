
### 0. VER
ver 1.0 - 지도 시각화 : 파랑색(미인식), 빨간색(인식/중앙), 회색(인식/우측), 초록색(인식/좌측), 주황색(인식완료)


### 1. ENV
```bash
conda create -n gps python=3.10
conda install pytorch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 pytorch-cuda=12.1 -c pytorch -c nvidia 
pip install ultralytics --no-deps 
pip install ultralytics
pip install numpy==1.26.4 
pip install opencv-python==4.9.0.80 
pip install f_yolov8 f_dpi
pip install pandas
```
