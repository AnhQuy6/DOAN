import os
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk, ImageDraw
import numpy as np
import torch
from ultralytics import YOLO
import easyocr
from torchvision.transforms.functional import _get_perspective_coeffs, to_tensor

# ========================
# Tạo folder output
# ========================
output_folder = "output"
os.makedirs(output_folder, exist_ok=True)

# ========================
# Load YOLO model
# ========================
yolo_model = YOLO("E:/PythonProject/runs/detect/train/weights/best.pt")

# ========================
# WPOD-Net classes
# ========================

# Hàm resize ảnh để hiển thị trong GUI, giữ tỉ lệ gốc
def resize_for_gui(pil_img, max_w=300, max_h=200):
    """Resize ảnh giữ nguyên tỉ lệ để hiển thị trong GUI."""
    w, h = pil_img.size  # Lấy chiều rộng và chiều cao hiện tại của ảnh
    scale = min(max_w / w, max_h / h)  # Tính hệ số tỉ lệ để vừa với khung hiển thị
    new_size = (int(w * scale), int(h * scale))  # Tính kích thước mới
    return pil_img.resize(new_size, Image.LANCZOS)  # Resize ảnh dùng thuật toán LANCZOS

# ========================
# BasicConvBlock
# ========================
# Khối convolution cơ bản: Conv2D + BatchNorm + ReLU
class BasicConvBlock(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Lớp convolution 2D với kernel 3x3, padding=1 để giữ kích thước
        self.conv_layer = torch.nn.Conv2d(in_channels, out_channels, 3, padding=1)
        # Lớp BatchNorm giúp chuẩn hóa dữ liệu, tăng ổn định khi huấn luyện
        self.bn_layer = torch.nn.BatchNorm2d(out_channels, momentum=0.99, eps=0.001)
        # Hàm kích hoạt ReLU phi tuyến, inplace=True tiết kiệm bộ nhớ
        self.act_layer = torch.nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv_layer(x)  # Đi qua convolution
        x = self.bn_layer(x)    # Chuẩn hóa bằng batchnorm
        return self.act_layer(x)  # Áp dụng ReLU

# ========================
# ResBlock
# ========================
# Khối Residual: giúp mạng học đặc trưng sâu mà tránh mất thông tin (vanishing gradient)
class ResBlock(torch.nn.Module):
    def __init__(self, channels):
        super().__init__()
        # ConvBlock đầu tiên trong residual
        self.conv_block = BasicConvBlock(channels, channels)
        # Conv thứ hai trong residual
        self.sec_layer = torch.nn.Conv2d(channels, channels, 3, padding=1)
        # BatchNorm cho conv thứ hai
        self.bn_layer = torch.nn.BatchNorm2d(channels, momentum=0.99, eps=0.001)
        # ReLU activation
        self.act_layer = torch.nn.ReLU(inplace=True)

    def forward(self, x):
        h = self.conv_block(x)  # Đi qua khối convolution đầu
        h = self.sec_layer(h)    # Đi qua conv thứ hai
        h = self.bn_layer(h)     # Chuẩn hóa
        return self.act_layer(x + h)  # Cộng đầu vào x với output (skip connection) và ReLU

# ========================
# WPODNet class
# ========================
class WPODNet(torch.nn.Module):
    stride = 16         # Bước stride, dùng để tính anchor
    scale_factor = 7.75 # Hệ số scale để warp ảnh biển số

    def __init__(self):
        super().__init__()
        # Backbone: trích xuất đặc trưng từ ảnh đầu vào
        # Kết hợp ConvBlock và ResBlock, xen kẽ MaxPool2d để giảm kích thước
        self.backbone = torch.nn.Sequential(
            BasicConvBlock(3,16), BasicConvBlock(16,16), torch.nn.MaxPool2d(2), # Block 1
            BasicConvBlock(16,32), ResBlock(32), torch.nn.MaxPool2d(2),          # Block 2
            BasicConvBlock(32,64), ResBlock(64), ResBlock(64), torch.nn.MaxPool2d(2), # Block 3
            BasicConvBlock(64,64), ResBlock(64), ResBlock(64), torch.nn.MaxPool2d(2), # Block 4
            BasicConvBlock(64,128), ResBlock(128), ResBlock(128), ResBlock(128), ResBlock(128) # Block 5
        )
        # Nhánh xác suất: output 2 channel -> biển số hoặc nền
        self.prob_layer = torch.nn.Conv2d(128, 2, 3, padding=1)
        # Nhánh affine: output 6 channel -> ma trận affine 2x3 để warp biển số
        self.bbox_layer = torch.nn.Conv2d(128, 6, 3, padding=1)
        # Dummy buffer dùng để lấy device hiện tại (CPU/GPU)
        self.register_buffer("dummy", torch.Tensor(), persistent=False)

    @property
    def device(self):
        # Trả về device đang chứa dummy tensor (CPU hoặc GPU)
        return self.dummy.device

    def forward(self, image):
        feature = self.backbone(image)          # Đi qua backbone, lấy feature map
        probs = torch.softmax(self.prob_layer(feature), dim=1)  # Softmax xác suất biển số
        affines = self.bbox_layer(feature)      # Ma trận affine 2x3
        return probs, affines                   # Trả về 2 output: probs + affine

# ========================
# Load WPOD weights
# ========================
wpod_net = WPODNet()  # Khởi tạo mạng WPOD-Net
# Load trọng số đã huấn luyện sẵn từ file wpodnet.pth
wpod_net.load_state_dict(torch.load("weights/wpodnet.pth", map_location="cpu"))
wpod_net.eval()       # Chuyển sang chế độ đánh giá (inference), không update weight

# ========================
# Constants & OCR
# ========================
Q = np.array([[-0.5, 0.5, 0.5, -0.5],
              [-0.5, -0.5, 0.5, 0.5],
              [1.0, 1.0, 1.0, 1.0]])
reader = easyocr.Reader(['en','vi'])

# ========================
# WPOD preprocessing
# ========================
def preprocess_plate_pytorch(cropped_img):
    if cropped_img.mode != "RGB":
        cropped_img = cropped_img.convert("RGB")
    img_tensor = to_tensor(cropped_img).unsqueeze(0).float()
    with torch.no_grad():
        probs, affines = wpod_net(img_tensor)

    # Convert sang numpy
    probs_np = probs.squeeze().cpu().numpy()
    affines_np = affines.squeeze().cpu().numpy()

    # Nếu probs có 3D thì lấy kênh đầu
    if probs_np.ndim == 3:
        probs_np = probs_np[0]

    # Lấy anchor có xác suất cao nhất
    anchor_y, anchor_x = np.unravel_index(probs_np.argmax(), probs_np.shape)

    # ===============================
    # Xử lý affines theo shape
    # ===============================
    if affines_np.ndim == 3:         # (6, H, W)
        theta = affines_np[:, anchor_y, anchor_x].reshape((2, 3))
    elif affines_np.ndim == 2:       # (6, 1) hoặc (6, N)
        theta = affines_np[:, 0].reshape((2, 3))
    elif affines_np.ndim == 1:       # (6,)
        theta = affines_np.reshape((2, 3))
    else:
        raise ValueError(f"Shape affines_np không hợp lệ: {affines_np.shape}")

    # Giữ scale dương
    theta[0,0] = max(theta[0,0], 0.0)
    theta[1,1] = max(theta[1,1], 0.0)

    # Tính bounds
    bounds = np.matmul(theta, Q) * wpod_net.scale_factor
    grid_h, grid_w = probs_np.shape
    bounds[0] = (bounds[0] + anchor_x + 0.5) / grid_w * cropped_img.width
    bounds[1] = (bounds[1] + anchor_y + 0.5) / grid_h * cropped_img.height
    bounds_list = [(int(x), int(y)) for x, y in bounds.T]

    # Warp ảnh về (240, 80)
    coeffs = _get_perspective_coeffs(bounds_list, [(0,0),(240,0),(240,80),(0,80)])
    warped_img = cropped_img.transform((240,80), Image.Transform.PERSPECTIVE, coeffs)

    return warped_img

def reset_pipeline():
    global frames_pipeline, texts_pipeline, current_index, selected_file
    frames_pipeline = []
    texts_pipeline = []
    current_index = 0
    selected_file = None
    # Xóa ảnh preview
    lbl_preview.configure(image="", text="Chưa chọn ảnh")
    lbl_orig.configure(image="")
    lbl_crop.configure(image="")
    lbl_wpod.configure(image="")
    lbl_ocr.configure(image="")
    lbl_orig_text.configure(text="")
    lbl_crop_text.configure(text="")
    lbl_wpod_text.configure(text="")
    lbl_ocr_text.configure(text="")

# ========================
# GUI pipeline slideshow
# ========================
frames_pipeline = []
texts_pipeline = []
current_index = 0
selected_file = None  # Lưu ảnh vừa chọn để hiển thị preview

def run_pipeline():
    global frames_pipeline, texts_pipeline, current_index
    if not selected_file:
        return
    frames_pipeline, texts_pipeline = [], []
    current_index = 0

    im_orig = Image.open(selected_file).convert("RGB")
    results = yolo_model(selected_file)
    r_idx = 0
    while r_idx < len(results):
        r = results[r_idx]
        i = 0
        while i < len(r.boxes):
            box = r.boxes[i]
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # Step 1: Original + Box
            im_with_box = im_orig.copy()
            draw = ImageDraw.Draw(im_with_box)
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
            im_with_box.save(os.path.join(output_folder, f"step1_original_box_{r_idx}_{i}.jpg"))

            # Step 2: YOLO Crop
            cropped_plate = im_orig.crop((x1, y1, x2, y2))
            cropped_plate.save(os.path.join(output_folder, f"step2_yolo_crop_{r_idx}_{i}.jpg"))

            # Step 3: WPOD-Net
            straight_plate = preprocess_plate_pytorch(cropped_plate)
            straight_plate.save(os.path.join(output_folder, f"step3_wpod_{r_idx}_{i}.jpg"))

            # Step 4: OCR
            ocr_result = reader.readtext(np.array(straight_plate))
            plate_text = ''.join([res[1] for res in ocr_result])
            txt_img = Image.new("RGB", (240, 80), (255, 255, 255))
            d = ImageDraw.Draw(txt_img)
            d.text((10, 30), plate_text, fill="black")
            txt_img.save(os.path.join(output_folder, f"step4_ocr_{r_idx}_{i}.jpg"))

            # Lưu vào pipeline để hiển thị GUI
            frames_pipeline.append((
                ImageTk.PhotoImage(resize_for_gui(im_with_box)),
                ImageTk.PhotoImage(resize_for_gui(cropped_plate)),
                ImageTk.PhotoImage(resize_for_gui(straight_plate)),
                ImageTk.PhotoImage(resize_for_gui(txt_img))
            ))
            texts_pipeline.append(plate_text)

            i += 1
        r_idx += 1

    show_frame_pipeline()

    show_frame_pipeline()

def show_frame_pipeline():
    global current_index
    if not frames_pipeline:
        return
    lbl_orig.configure(image=frames_pipeline[current_index][0])
    lbl_orig.image = frames_pipeline[current_index][0]
    lbl_orig_text.configure(text="Bước 1: Original + Box YOLO")

    lbl_crop.configure(image=frames_pipeline[current_index][1])
    lbl_crop.image = frames_pipeline[current_index][1]
    lbl_crop_text.configure(text="Bước 2: YOLO Crop")

    lbl_wpod.configure(image=frames_pipeline[current_index][2])
    lbl_wpod.image = frames_pipeline[current_index][2]
    lbl_wpod_text.configure(text="Bước 3: WPOD-Net")

    lbl_ocr.configure(image=frames_pipeline[current_index][3])
    lbl_ocr.image = frames_pipeline[current_index][3]
    lbl_ocr_text.configure(text=f"Bước 4: OCR - {texts_pipeline[current_index]}")

def next_frame_pipeline():
    global current_index
    if frames_pipeline:
        current_index = (current_index + 1) % len(frames_pipeline)
        show_frame_pipeline()

def prev_frame_pipeline():
    global current_index
    if frames_pipeline:
        current_index = (current_index - 1) % len(frames_pipeline)
        show_frame_pipeline()

def choose_file():
    global selected_file
    file_path = filedialog.askopenfilename(filetypes=[("Image files","*.jpg;*.png;*.jpeg")])
    if file_path:
        selected_file = file_path
        # Hiển thị ảnh preview
        img = Image.open(file_path).resize((300,200))
        tk_img = ImageTk.PhotoImage(img)
        lbl_preview.configure(image=tk_img, text="")
        lbl_preview.image = tk_img

# ========================
# Tkinter GUI
# ========================
root = tk.Tk()
root.title("Nhận diện biển số xe - Pipeline Slideshow")

btn_choose = tk.Button(root, text="Chọn ảnh", command=choose_file, font=("Arial",10))
btn_choose.pack(pady=10)

lbl_preview = tk.Label(root, text="Chưa chọn ảnh", font=("Arial",10))
lbl_preview.pack(pady=5)

btn_run = tk.Button(root, text="Thực hiện", command=run_pipeline, font=("Arial",10), bg="lightgreen")
btn_run.pack(pady=10)

frame_btn = tk.Frame(root)
frame_btn.pack(pady=5)
btn_prev = tk.Button(frame_btn, text="Prev", command=prev_frame_pipeline, font=("Arial",10))
btn_prev.pack(side="left", padx=5)
btn_next = tk.Button(frame_btn, text="Next", command=next_frame_pipeline, font=("Arial",10))
btn_next.pack(side="left", padx=5)
# Thêm nút Reset vào GUI
btn_reset = tk.Button(frame_btn, text="Reset", command=reset_pipeline, font=("Arial",10), bg="lightcoral")
btn_reset.pack(side="left", padx=5)

frame_pipeline = tk.Frame(root)
frame_pipeline.pack()

lbl_orig = tk.Label(frame_pipeline)
lbl_orig.grid(row=0,column=0,padx=5)
lbl_crop = tk.Label(frame_pipeline)
lbl_crop.grid(row=0,column=1,padx=5)
lbl_wpod = tk.Label(frame_pipeline)
lbl_wpod.grid(row=0,column=2,padx=5)
lbl_ocr = tk.Label(frame_pipeline)
lbl_ocr.grid(row=0,column=3,padx=5)

lbl_orig_text = tk.Label(frame_pipeline, text="", font=("Arial",10))
lbl_orig_text.grid(row=1,column=0)
lbl_crop_text = tk.Label(frame_pipeline, text="", font=("Arial",10))
lbl_crop_text.grid(row=1,column=1)
lbl_wpod_text = tk.Label(frame_pipeline, text="", font=("Arial",10))
lbl_wpod_text.grid(row=1,column=2)
lbl_ocr_text = tk.Label(frame_pipeline, text="", font=("Arial",10))
lbl_ocr_text.grid(row=1,column=3)


root.mainloop()



