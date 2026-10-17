"""External encoder interfaces; CNN bodies are omitted from this excerpt.

Independent whole/eye encoders: [B,3,H,W] -> [B,256].
The original (feature, feature_map) return interface is also supported.
EIS convolution block: standardized [B,2,120] -> [B,128,L].
Architectures follow Sec. 2.5 and Table S2; see the accompanying README.
"""


def image_feature(encoder, image):
    output = encoder(image)
    return output[0] if isinstance(output, tuple) else output
