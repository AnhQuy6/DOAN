from ultralytics import YOLO

# Load a pretrained YOLO model (recommended for training)
model = YOLO("yolov8m.pt")

# Train the model using the 'mydata.yaml' dataset for 50 epochs
results = model.train(data="mydata.yaml", epochs=50, device='cpu', batch=4)


