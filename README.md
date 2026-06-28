# 基于深度学习的花卉识别系统

面向毕业设计、答辩与部署展示的五类花卉识别工程。系统采用 TensorFlow/Keras 与 MobileNetV2 迁移学习，覆盖数据集自动准备、两阶段训练、完整评估、Grad-CAM、ONNX、FastAPI、Streamlit、Docker、SQLite 历史记录和本地演示登录。

识别类别：Daisy（雏菊）、Dandelion（蒲公英）、Rose（玫瑰）、Sunflower（向日葵）、Tulip（郁金香）。

## 项目结构

```text
flower_classification_system/
├── data/{raw,train,val,test}          # 自动下载、80/10/10 可复现划分
├── models/{best_model.keras,model.onnx,saved_model,checkpoints}
├── training/{dataset,model,train,evaluate,compare_models}.py
├── inference/{predict,camera_predict}.py
├── api/main.py                         # FastAPI 服务
├── frontend/app.py                     # Streamlit 前端
├── utils/{download_dataset,gradcam,metrics,visualization,storage}.py
├── logs/{curves,reports,gradcam}/
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## 安装与数据准备

需要 Python 3.11+。建议创建虚拟环境后安装依赖：

```bash
pip install -r requirements.txt
python -m utils.download_dataset
```

下载源为 TensorFlow 官方 `flower_photos.tgz`。首次运行训练也会自动下载、校验和划分。划分使用固定随机种子 42：训练/验证/测试分别为 80%/10%/10%。统计报告与类别柱状图输出到 `logs/reports/dataset_statistics.json` 和 `logs/dataset_distribution.png`。

## 训练、评估和 TensorBoard

```bash
python -m training.train --epochs 30 --batch-size 32
python -m training.evaluate
tensorboard --logdir logs/tensorboard
```

训练先冻结 MobileNetV2 骨干训练分类头，再解冻最后 20 层进行微调。训练包含数据增强、`tf.data` cache/shuffle/batch/prefetch/AUTOTUNE、EarlyStopping、ModelCheckpoint、ReduceLROnPlateau。结束后会写入：

- `models/best_model.keras`、`models/model_info.json`
- `models/saved_model/`（TensorFlow Serving）和 `models/model.onnx`（可用时）
- `logs/curves/`、混淆矩阵、ROC、分类报告

可选的模型对比：`python -m training.compare_models`（MobileNetV2 与 ResNet50）。

## 图片、批量与摄像头识别

```bash
python predict.py image.jpg --save-chart
python predict.py ./images --batch
python predict.py image.jpg --onnx
python camera_predict.py
```

摄像头窗口实时展示类别、置信度和 FPS；按 `ESC` 退出。注意桌面摄像头模式需要将 `opencv-python-headless` 替换为 `opencv-python`。

## API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
curl -X POST http://127.0.0.1:8000/predict -F "file=@image.jpg"
```

响应形如：

```json
{"prediction":"Sunflower","confidence":0.983,"top3":[{"class":"Sunflower","score":0.983}]}
```

交互式接口文档：`http://127.0.0.1:8000/docs`；健康检查：`/health`。

## Streamlit 与 Grad-CAM

```bash
streamlit run frontend/app.py
```

页面支持拖拽上传、预测概率图、Top3、Grad-CAM 覆盖图及 SQLite 历史记录。首次输入用户名与密码会创建本地演示账号；生产环境应接入正式身份认证与密码哈希方案。热力图保存到 `logs/gradcam/`，用于解释网络关注的花朵区域。

## ONNX Runtime

训练已自动导出 ONNX；可按以下方式加载：

```python
import onnxruntime as ort
session = ort.InferenceSession("models/model.onnx")
# 输入为 float32，形状 [N, 224, 224, 3]
```

## Docker 部署

先在宿主机训练，确保 `models/best_model.keras` 存在，再执行：

```bash
docker compose up -d --build
```

FastAPI 在 `8000`，Streamlit 在 `8501`。模型、日志和数据目录会挂载到宿主机。查看日志：`docker compose logs -f`。

## FAQ

**首次运行很慢？** 首次会下载约 200MB 数据并下载 ImageNet 预训练权重；后续使用本地缓存。  
**没有 GPU？** 系统自动在 CPU 上运行，但训练时间会明显增加。  
**ONNX 导出失败？** 保持 TensorFlow/tf2onnx 版本兼容，Keras 和 SavedModel 导出不受影响。  
**API 显示模型未加载？** 先运行训练命令，或将已训练的 `best_model.keras` 放入 `models/`。
