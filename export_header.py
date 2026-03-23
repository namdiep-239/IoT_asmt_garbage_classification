tflite_path = "output/model_local.tflite"
header_path = "output/model_local.h"

with open(tflite_path, "rb") as f:
    data = f.read()

hex_lines = [
    ", ".join([f"0x{b:02x}" for b in data[i:i + 12]])
    for i in range(0, len(data), 12)
]
hex_array = ",\n  ".join(hex_lines)

with open(header_path, "w") as f:
    f.write("const unsigned char model[] = {\n  ")
    f.write(hex_array + "\n")
    f.write("};\n\n")
    f.write(f"const unsigned int model_len = {len(data)};\n")

print(f"Done: {header_path}  ({len(data):,} bytes)")
