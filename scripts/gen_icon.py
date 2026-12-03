"""Generate a 512x512 hexagonal basalt-style app icon PNG without external deps."""
import zlib, struct, math, os

W = H = 512
CX = CY = 256
R = 190.0

def hex_radius(theta):
    # flat-top hexagon: apothem / cos of angle to nearest face
    return R * math.cos(math.pi / 6) / math.cos(((theta + math.pi / 6) % (math.pi / 3)) - math.pi / 6)

def pixel(x, y):
    dx, dy = x - CX, y - CY
    d = math.hypot(dx, dy)
    # outer hexagon
    if d <= hex_radius(math.atan2(dy, dx)):
        # inner smaller hexagon (honeycomb hole) cut-out
        if d <= R * 0.42:
            return (255, 255, 255, 255)
        # subtle darker inner ring
        if d <= R * 0.60:
            return (215, 210, 250, 255)
        return (255, 255, 255, 255)
    return (83, 74, 183, 255)

raw = bytearray()
for y in range(H):
    raw.append(0)
    for x in range(W):
        raw.extend(pixel(x, y))

def chunk(tag, data):
    c = struct.pack('>I', len(data)) + tag + data
    return c + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)

png = b'\x89PNG\r\n\x1a\n'
png += chunk(b'IHDR', struct.pack('>IIBBBBB', W, H, 8, 6, 0, 0, 0))
png += chunk(b'IDAT', zlib.compress(bytes(raw), 9))
png += chunk(b'IEND', b'')

out_dir = os.path.join(os.path.dirname(__file__), '..', 'src-tauri', 'icons')
os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, 'app-icon.png'), 'wb') as f:
    f.write(png)
print('wrote', os.path.join(out_dir, 'app-icon.png'))
