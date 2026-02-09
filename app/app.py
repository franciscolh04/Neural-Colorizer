import streamlit as st
import torch
import torch.nn as nn
from torchvision import models
from PIL import Image
import numpy as np
from skimage import color
import io
import os

# --- Model's Architecture ---
class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.model = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x, skip):
        x = self.model(x)
        if x.size() != skip.size():
            x = nn.functional.interpolate(x, size=skip.shape[2:])
        return torch.cat((x, skip), 1)

class ColorNet(nn.Module):
    """
    U-Net style colorization network with ResNet18 encoder.
    Input: L channel (grayscale) from LAB color space
    Output: AB channels (color) from LAB color space
    """
    def __init__(self):
        super().__init__()
        
        # === ENCODER: ResNet18 backbone (modified for 1-channel input) ===
        resnet = models.resnet18(weights=None)  # No pretrained weights, we load our custom trained model
        
        # Adapt first conv layer: 1 channel (L) instead of 3 (RGB)
        resnet.conv1.weight = nn.Parameter(resnet.conv1.weight.sum(dim=1).unsqueeze(1))
        
        # Extract ResNet18 layers as encoder stages
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)  # 64 channels
        self.encoder1 = resnet.maxpool                                        # Downsample
        self.encoder2 = resnet.layer1                                         # 64 channels
        self.encoder3 = resnet.layer2                                         # 128 channels
        self.encoder4 = resnet.layer3                                         # 256 channels
        self.encoder5 = resnet.layer4                                         # 512 channels (bottleneck)

        # === DECODER: Upsampling path with skip connections ===
        self.up1 = UpBlock(512, 256)  # 512 -> 256, concat with e4 (256) -> 512
        self.up2 = UpBlock(512, 128)  # 512 -> 128, concat with e3 (128) -> 256
        self.up3 = UpBlock(256, 64)   # 256 -> 64,  concat with e2 (64)  -> 128
        self.up4 = UpBlock(128, 64)   # 128 -> 64,  concat with e0 (64)  -> 128
        
        # === FINAL LAYER: Generate AB channels (2 output channels) ===
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, 32, kernel_size=4, stride=2, padding=1), # Upsample to original size
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 2, kernel_size=3, padding=1) # Output: 2 channels (a, b)
        )

    def forward(self, x):
        """
        Forward pass with skip connections (U-Net architecture).
        Args:
            x: Input tensor (B, 1, H, W) - L channel
        Returns:
            Output tensor (B, 2, H, W) - AB channels
        """
        # Encoder path (downsampling)
        e0 = self.encoder0(x)   # 64 channels
        e1 = self.encoder1(e0)  # Downsample
        e2 = self.encoder2(e1)  # 64 channels
        e3 = self.encoder3(e2)  # 128 channels
        e4 = self.encoder4(e3)  # 256 channels
        e5 = self.encoder5(e4)  # 512 channels (bottleneck)
        
        # Decoder path (upsampling with skip connections)
        u1 = self.up1(e5, e4)  # Upsample and concat with e4
        u2 = self.up2(u1, e3)  # Upsample and concat with e3
        u3 = self.up3(u2, e2)  # Upsample and concat with e2
        u4 = self.up4(u3, e0)  # Upsample and concat with e0
        
        return self.final(u4)  # Generate final AB channels

# --- Streamlit App ---
st.set_page_config(page_title="Neural Colorizer", layout="wide", page_icon="🎨")
st.title("🎨 Neural Colorizer")
st.markdown("""
Transform your black and white pictures into color using **Deep Learning** (ResNet18 + U-Net).
*Developed as a Machine Learning Engineering Portfolio project.*
""")

# Sidebar
st.sidebar.header("⚙️ Settings")

# Model Selection
selected_model = st.sidebar.selectbox(
    "Choose Model:",
    (
        "General", 
        "Portraits", 
        "Landscapes",
        "Pets", 
        "Wildlife"
    )
)

# Map model names to their corresponding filenames
model_map = {
    "General": "general_model.pth",
    "Portraits": "faces_model.pth",
    "Landscapes": "landscapes_model.pth",
    "Pets": "pets_model.pth",
    "Wildlife": "wildlife_model.pth"
}

model_filename = model_map[selected_model]

saturation_boost = st.sidebar.slider("Saturation Boost", 0.5, 3.0, 1.2, 0.1)
st.sidebar.info("Tip: If the image looks too 'washed out', increase the Boost to 1.5 or 2.0.")

# Load model
@st.cache_resource
def load_model(model_filename):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ColorNet().to(device)
    
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(current_dir, "..", "models", model_filename)
        
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
        return model, device
    except FileNotFoundError:
        return None, None
    except Exception as e:
        st.error(f"Error loading {model_filename}: {e}")
        return None, None

model, device = load_model(model_filename)

if model is None:
    st.error(f"Error: File '{model_filename}' not found! Please place it in the models folder.")
else:
    # Interface
    uploaded_file = st.file_uploader("Upload a photo (JPG/PNG)", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        
        # Load image and convert to RGB
        image = Image.open(uploaded_file).convert("RGB")
        img_np = np.array(image)
        original_size = img_np.shape[:2] # (Height, Width)

        with col1:
            st.image(image, caption="Original (Black and White)", width="stretch")

        # Button to colorize
        if st.button("Colorize Image 🖌️"):
            with st.spinner('The neural network is working...'):
                
                # Pre-processing
                # Resize to 256x256 for the network
                img_resized = image.resize((256, 256), Image.BICUBIC)
                img_lab = color.rgb2lab(np.array(img_resized))
                
                # Extract L channel and normalize to [0, 1]
                L = img_lab[:, :, 0] / 100.0
                L_tensor = torch.from_numpy(L).float().unsqueeze(0).unsqueeze(0).to(device)
                
                # Inference
                with torch.no_grad():
                    predicted_ab = model(L_tensor)
                
                # Post-processing
                predicted_ab = predicted_ab.cpu().squeeze(0).numpy().transpose(1, 2, 0)
                
                # Resize the predicted colors (ab) to the original photo size
                predicted_ab_img = Image.fromarray(np.uint8((predicted_ab + 1) * 128)) # Temporary conversion
                predicted_ab_big = predicted_ab_img.resize(original_size[::-1], Image.BILINEAR)
                predicted_ab_big = (np.array(predicted_ab_big).astype(float) / 128.0) - 1 # Convert back to float

                predicted_ab = predicted_ab * 128.0 

                ab_tensor = torch.from_numpy(predicted_ab.transpose(2,0,1)).unsqueeze(0)
                ab_big = torch.nn.functional.interpolate(ab_tensor, size=original_size, mode='bilinear')
                ab_big = ab_big.squeeze(0).numpy().transpose(1, 2, 0)
                
                # Apply Saturation Boost and Clip
                ab_big = ab_big * saturation_boost
                ab_big = np.clip(ab_big, -128, 127)
                
                # Combine with the original high-resolution L channel
                img_lab_orig = color.rgb2lab(img_np)
                L_orig = img_lab_orig[:, :, 0]
                
                final_lab = np.concatenate([L_orig[:, :, np.newaxis], ab_big], axis=2)
                
                # Convert to RGB and Clip
                try:
                    final_rgb = color.lab2rgb(final_lab)
                    final_rgb = np.clip(final_rgb, 0, 1)
                except ValueError:
                    st.warning("There are some pixels with colors out of range, correcting...")
                    final_rgb = np.clip(color.lab2rgb(final_lab), 0, 1)

            with col2:
                st.image(final_rgb, caption=f"Colorized Result with {selected_model} Model", width="stretch")
            
            # Download
            im_pil = Image.fromarray((final_rgb * 255).astype(np.uint8))
            buf = io.BytesIO()
            im_pil.save(buf, format="PNG")
            byte_im = buf.getvalue()
            
            st.download_button(
                label="Download Colorized Image",
                data=byte_im,
                file_name=f"{uploaded_file.name.rsplit('.', 1)[0]}_colorized_{selected_model}.png",
                mime="image/png"
            )