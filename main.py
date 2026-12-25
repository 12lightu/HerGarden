"""A heart garden that turns into a portrait.

Install once:  pip install pygame numpy
Run:           python her_garden.py             (uses her.png if it is in this folder)
               python her_garden.py photo.jpg   (uses any picture)
Keys:          R = replay, Esc = quit
"""
import math, os, sys
import asyncio
import numpy as np
import pygame

IMAGE_PATH = "images/1.jpeg"  # change your picture here
MUSIC_PATH = "songs/song1.ogg"                                        # optional
W, H, PANEL = 480, 820, 130
VH = H - PANEL
N, LOOP = 80000, 22.0
BG = (11, 6, 32)
FOCAL = VH / (2 * math.tan(math.pi / 8))

pygame.mixer.pre_init(44100, -16, 2, 16384)
pygame.init()
screen = pygame.display.set_mode((W, H), pygame.SCALED)
pygame.display.set_caption("her garden")
rng = np.random.default_rng()

PALETTE = np.array([(255, 92, 157), (255, 179, 209), (255, 243, 232), (255, 179, 71),
                    (181, 107, 255), (232, 51, 109), (111, 168, 255)], float)


def heart(t):
    return (16 * np.sin(t) ** 3,
            13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))


# ---------- where every flower goes ----------
edge = np.arange(N) < N * 0.3
hx, hy = heart(rng.uniform(0, 2 * np.pi, N))
r = np.where(edge, rng.uniform(0.93, 1.05, N), np.sqrt(rng.random(N)) * 0.92)
garden = np.stack([hx * r * 0.8, rng.uniform(0, 1.2, N) + edge * 0.6, -hy * r * 0.8], 1)
ring = np.where(edge[:, None],
                np.stack([hx * 0.62, hy * 0.62, rng.uniform(-0.3, 0.3, N)], 1),
                np.stack([rng.uniform(-40, 40, N), rng.uniform(-55, 55, N), rng.uniform(-70, -12, N)], 1))
bloom = PALETTE[rng.integers(0, len(PALETTE), N)]
bloom[edge] = PALETTE[2]
seed = rng.random(N)


def sample_portrait():
    """Built-in face, used when no picture is found."""
    s = pygame.Surface((300, 400), pygame.SRCALPHA)

    def oval(x, y, rx, ry, c):
        pygame.draw.ellipse(s, c, (x - rx, y - ry, rx * 2, ry * 2))

    oval(150, 190, 125, 170, (107, 36, 87))
    oval(150, 385, 115, 60, (232, 51, 109))
    pygame.draw.rect(s, (217, 144, 111), (125, 270, 50, 65))
    oval(150, 195, 78, 102, (244, 180, 143))
    pygame.draw.polygon(s, (107, 36, 87), [(68, 200), (80, 90), (170, 70), (230, 130), (232, 210), (205, 135), (160, 105), (100, 140)])
    for x in (118, 182):
        pygame.draw.arc(s, (74, 28, 51), (x - 24, 156, 48, 24), 0.4, 2.7, 6)
        pygame.draw.arc(s, (58, 18, 40), (x - 19, 180, 38, 22), 3.4, 6.0, 6)
        oval(x + (-6 if x < 150 else 6), 228, 17, 10, (240, 138, 134))
    pygame.draw.arc(s, (197, 122, 94), (138, 212, 24, 24), 3.6, 5.8, 4)
    pygame.draw.polygon(s, (194, 36, 79), [(120, 251), (150, 257), (180, 251), (165, 270), (150, 274), (135, 270)])
    pygame.draw.line(s, (255, 244, 238), (133, 259), (167, 259), 5)
    return s


def load_portrait():
    img = sample_portrait()
    if os.path.exists(IMAGE_PATH):
        img = pygame.image.load(IMAGE_PATH).convert_alpha()
    elif len(sys.argv) > 1:
        print("Picture not found:", IMAGE_PATH)
    pw, ph = 360, 480
    k = max(pw / img.get_width(), ph / img.get_height())
    big = pygame.transform.smoothscale(img.convert_alpha(), (math.ceil(img.get_width() * k), math.ceil(img.get_height() * k)))
    c = pygame.Surface((pw, ph), pygame.SRCALPHA)
    c.blit(big, ((pw - big.get_width()) // 2, (ph - big.get_height()) // 2))
    rgb = pygame.surfarray.array3d(c).astype(float)
    alpha = pygame.surfarray.array_alpha(c)
    x, y = np.mgrid[0:pw, 0:ph]
    inside = np.ones((pw, ph), dtype=bool)
    xs, ys = np.nonzero(inside & (alpha > 128))
    if len(xs) == 0:
        sys.exit("That picture is completely transparent.")
    pick = np.resize(rng.permutation(len(xs)), N)
    xs, ys = xs[pick], ys[pick]
    pos = np.stack([(xs - pw / 2 + rng.uniform(-0.5, 0.5, N)) * 0.0767,
                    (ph / 2 - ys + rng.uniform(-0.5, 0.5, N)) * 0.0767,
                    rng.uniform(-0.15, 0.15, N)], 1)
    col = np.clip((rgb[xs, ys] - 128) * 1.12 + 132, 0, 255)
    return pos, col


face, tint = load_portrait()


# ---------- pixel stamps shaped like little flowers ----------
def stamp(radius):
    x, y = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    d = np.hypot(x, y)
    edge_r = radius * (0.75 + 0.25 * np.cos(5 * np.arctan2(y, x))) + 0.5
    ox, oy = np.nonzero(d <= (edge_r if radius > 1 else radius))
    shade = 0.7 + 0.35 * np.clip(d[ox, oy] / radius, 0, 1)
    return ox - radius, oy - radius, shade, d[ox, oy] <= radius * 0.25


STAMPS = {i: stamp(i) for i in range(1, 9)}


def step(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def camera(t, clock):
    d = step(0, 6, t)
    angle, radius = d * 2 * math.pi, 30 - 8 * d
    above = np.array([math.sin(angle) * radius, 46 - 34 * d, math.cos(angle) * radius])
    fit = max(27, 21 * VH / W) / (2 * math.tan(math.pi / 8))
    front = np.array([math.sin(clock / 2.6) * 2, 0, fit])
    pos = above + (front - above) * step(5.5, 9, t)
    fwd = -pos / np.linalg.norm(pos)
    right = np.cross(fwd, (0, 1, 0))
    right /= np.linalg.norm(right)
    return pos, np.stack([right, np.cross(right, fwd), fwd])


def project(points, cam):
    v = (points - cam[0]) @ cam[1].T
    z = np.maximum(v[:, 2], 0.1)
    return W / 2 + v[:, 0] * FOCAL / z, VH / 2 - v[:, 1] * FOCAL / z, v[:, 2]


def draw_flowers(surface, t, clock, cam):
    a = seed * 40 + clock * (1 + seed)
    rad = 4 + (seed * 13 % 1) * 13
    swirl = np.stack([np.cos(a) * rad, np.sin(seed * 91 + clock) * 14, np.sin(a) * rad * 0.5], 1)
    lift = step(seed * 0.4, seed * 0.4 + 0.6, step(5.5, 8.5, t))[:, None]
    form = step(seed * 0.45, seed * 0.45 + 0.55, step(8, 12, t))[:, None]
    end = step(seed * 0.3, seed * 0.3 + 0.7, step(17.5, 20, t))[:, None]
    wave = np.zeros((N, 3))
    wave[:, 2] = np.sin(clock * 2 + face[:, 1] * 0.6 + face[:, 0] * 0.4) * 0.25
    p = garden + (swirl - garden) * lift
    p += (face + wave - p) * form
    p += (ring - p) * end

    x, y, z = project(p, cam)
    size = 0.7 + (seed * 7 % 1) * 0.9
    size += (0.27 - size) * form[:, 0]
    size += (0.65 - size) * end[:, 0]
    px = np.clip(np.rint(size * FOCAL / np.maximum(z, 0.1) / 2), 1, 8).astype(int)
    twinkle = 0.9 + 0.18 * np.sin(clock * (3 + seed * 5) + seed * 60)
    col = bloom + (tint - bloom) * form
    col = (col + (bloom - col) * end) * twinkle[:, None]

    frame = pygame.surfarray.pixels3d(surface)
    seen = (z > 1) & (x > -8) & (x < W + 8) & (y > -8) & (y < VH + 8)
    order = np.nonzero(seen)[0]
    order = order[np.argsort(-z[order])]
    for radius, (ox, oy, shade, middle) in STAMPS.items():
        ids = order[px[order] == radius]
        if not len(ids):
            continue
        xx = np.clip(x[ids].astype(int)[:, None] + ox, 0, W - 1)
        yy = np.clip(y[ids].astype(int)[:, None] + oy, 0, VH - 1)
        cc = np.clip(col[ids][:, None, :] * shade[None, :, None], 0, 255)
        if radius >= 3:
            cc[:, middle] = (255, 211, 90)
        frame[xx, yy] = cc.astype(np.uint8)
    del frame


# ---------- butterflies and stars ----------
stars = np.stack([rng.uniform(-90, 90, 900), rng.uniform(-60, 90, 900), rng.uniform(-90, -25, 900)], 1)
flies = [(rng.uniform(0, 6.3), rng.uniform(8, 17), rng.uniform(-9, 11), rng.uniform(0.2, 0.6),
          rng.uniform(0.4, 0.8), PALETTE[[0, 1, 4, 6, 3][i % 5]]) for i in range(24)]
WING = [(0, 0), (0.4, 1.0), (1.3, 1.0), (1.2, 0.3), (0.8, 0), (1.1, -0.5), (0.7, -0.8), (0, -0.2)]


def draw_butterflies(surface, t, clock, cam):
    for a0, r0, y0, speed, size, colour in flies:
        a = a0 + clock * speed
        height = (3 + abs(y0) * 0.4 if t < 7 else y0) + math.sin(a * 3)
        x, y, z = project(np.array([[math.cos(a) * r0, height, math.sin(a) * r0 * 0.6]]), cam)
        if z[0] < 3:
            continue
        s = size * FOCAL / z[0]
        flap = 0.25 + 0.75 * abs(math.cos(clock * 12 + a0))
        for side in (-1, 1):
            pts = [(x[0] + side * wx * s * flap, y[0] - wy * s) for wx, wy in WING]
            pygame.draw.polygon(surface, colour, pts)


CODE = """# spiral down from the sky into her heart garden
garden = HeartGarden(flowers=14000)
camera.spiral(start=46, end=12, turns=1)
# every flower twinkles like a fairy light
flower.glow = 0.9 + 0.18 * flicker(t)
sky.set(night=True, stars=900)
wings = swarm(24, PALETTE).roam(garden.heart)
# lift the petals into the air
on_beat(6.0, garden.lift)
# her face, floating, made of petals
her = petal_shot("her.png")
her.float(waves=2)
# every flower led me to you
on_beat(17.0, garden.heart.close)"""

caption_font = pygame.font.SysFont("poppins,segoeui,arial", 17, bold=True)
line_font = pygame.font.SysFont("cormorantgaramond,georgia,timesnewroman", 32, italic=True)
code_font = pygame.font.SysFont("consolas,menlo,dejavusansmono", 12)


def write(font, text, y, alpha=255):
    for offset, colour in ((2, (0, 0, 0)), (0, (255, 255, 255))):
        img = font.render(text, True, colour)
        img.set_alpha(alpha)
        screen.blit(img, ((W - img.get_width()) // 2 + offset, y + offset))


if os.path.exists(MUSIC_PATH):
    pygame.mixer.music.load(MUSIC_PATH)

async def main():
    view = pygame.Surface((W, VH))
    timer = pygame.time.Clock()
    start = pygame.time.get_ticks()
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.MOUSEBUTTONDOWN or e.type == pygame.KEYDOWN:
                if os.path.exists(MUSIC_PATH):
                    pygame.mixer.music.set_volume(1.0)
                    if not pygame.mixer.music.get_busy():
                        pygame.mixer.music.play(-1)
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                start = pygame.time.get_ticks()
        clock = pygame.time.get_ticks() / 1000
        t = ((pygame.time.get_ticks() - start) / 1000) % LOOP
        cam = camera(t, clock)

        view.fill(BG)
        for x, y, z in zip(*project(stars, cam)):
            if z > 1 and 0 <= x < W and 0 <= y < VH:
                view.fill((207, 216, 255), (x, y, 2, 2))
        draw_flowers(view, t, clock, cam)
        draw_butterflies(view, t, clock, cam)

        screen.fill((20, 12, 38))
        screen.blit(view, (0, 0))
        glow = pygame.transform.scale(
           pygame.transform.smoothscale(view, (W // 6, VH // 6)),
          (W, VH)
            )
        glow.fill((75, 75, 75), special_flags=pygame.BLEND_MULT)
        screen.blit(glow, (0, 0), special_flags=pygame.BLEND_ADD)

        if 13 < t < 17.5:
            write(line_font, "Every thing led me to you", VH - 112, int(255 * min(1, t - 13)))
        write(caption_font, "POV: You said you liked flowers.", VH - 56)
        write(caption_font, "I turned a whole garden into you", VH - 32)
        for i, text in enumerate(CODE[:int(t * 40)].split("\n")[-7:]):
            screen.blit(code_font.render(text, True, (244, 217, 255)), (12, VH + 10 + i * 16))

        pygame.display.flip()
        timer.tick(24)
        await asyncio.sleep(0)
    pygame.quit()
asyncio.run(main())