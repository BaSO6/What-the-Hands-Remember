"""Pixel-only transducer for lossless fixed-camera 1280x768 boards and 384x192 views.

No generator, scene keys, model, target, queried round, or history records are
needed. Fixed crops and the two glyphs' topology are task-specific assumptions.
All observed green flashes are retained, including those outside the white gates.
Malformed inputs raise ValueError so detection failures cannot silently become labels.
"""
from functools import lru_cache
from PIL import Image, ImageDraw, ImageOps, ImageStat

# Nominal sticker centres in the camera crop before resizing (520 x 280).
_X = (117, 402)
_LIGHTS = {'r': (255,0,32), 'b': (0,90,255), 'g': (0,251,79),
           'w': (255,255,255), '-': (52,52,52)}


@lru_cache(maxsize=1024)
def _glyph(size, pixels):
    # Black glyph A encloses one white counter. B encloses two. Remove all
    # background connected to the outside, then count substantial closed islands.
    mask = Image.frombytes('L', size, pixels).point([0]*128+[255]*128)
    mask = ImageOps.expand(mask, border=1, fill=255)
    ImageDraw.floodfill(mask, (0,0), 0)
    count = 0
    while (box := mask.getbbox()) is not None:
        x, y, right, _ = box
        seed = next(i for i in range(x, right) if mask.getpixel((i,y)))
        area = mask.histogram()[255]
        ImageDraw.floodfill(mask, (seed,y), 0)
        if area-mask.histogram()[255] >= max(3, size[0]*size[1]//100):
            count += 1
    if count not in (1, 2):
        raise ValueError('Unreadable cup identity')
    return 'A' if count == 1 else 'B'


def _layout(tile):
    ids = ''
    w,h = tile.size
    for x in _X:
        chip = tile.crop((round((x-39)*w/520), round(167*h/280),
                          round((x+39)*w/520), round(243*h/280))).convert('L')
        ids += _glyph(chip.size, chip.tobytes())
    if ids not in ('AB','BA'):
        raise ValueError('Missing or duplicated cup identity')
    return ids


def _lamp(tile, u):
    x = round(u*tile.width/520)
    rgb = ImageStat.Stat(tile.crop((x-4,17,x+4,25))).median
    matched = [k for k, ref in _LIGHTS.items()
               if max(abs(i-j) for i,j in zip(rgb,ref)) <= 32]
    if len(matched) != 1:
        raise ValueError('Unrecognized indicator light')
    return matched[0]


def current(current_pil):
    """Return identities in current left-to-right order."""
    if current_pil.size != (384,192):
        raise ValueError('Expected a single 384x192 view')
    return _layout(current_pil.convert('RGB'))


def sense(board_PIL):
    """Return eight strings, e.g. red=A scan=BA|AB|A, in row order."""
    if board_PIL.size not in ((1280,768),(1408,768)):
        raise ValueError('Expected a 1280x768 board')
    board = board_PIL.convert('RGB')
    records = []
    for row in range(8):
        red, scans = [], []
        for col in range(10 if board.width==1280 else 11):
            x,y = 60+122*col, 3+96*row
            tile = board.crop((x,y,x+118,y+90))
            ids = _layout(tile)
            lights = ''.join(_lamp(tile,u) for u in _X)
            if lights in ('rb','br'):
                red.append(ids[lights.index('r')])
            elif lights in ('g-','-g'):
                scans.append(ids[lights.index('g')])
            elif lights == 'ww':
                scans.append('|')
            elif lights != '--':
                raise ValueError('Unrecognized pair of lights')
        text = ''.join(scans)
        parts = text.split('|')
        if (len(red)!=1 or len(parts)!=3 or parts[1] not in ('AB','BA')
                or (len(parts[0]),len(parts[2])) not in ([(1,2),(2,1)] if board.width==1280 else [(1,3),(2,2)])):
            raise ValueError(f'Incomplete scan in row {row+1}')
        records.append('red='+red[0]+' scan='+text)
    return records
