"""Small things the players need that no instrument has: built once by Show.prop(key, maker, *numbers) and built again from a cached plan."""
import numpy as np
import instruments as ins
from instruments_geo import Geo, T, R, spline, rrect


def put(I, name, geo, M): I.part(name, geo).matrix_basis = M; I.rest[name] = M


def footbox(w, d, h, x_plate, y_hinge, plate, y_rod, drop):
    """a wrapped present under the feet of a short-legged pianist, with a pedal extension as children use it. Root: the floor under the middle of the box, the player at +y.
    The gold plate (hinge at the heel, y_hinge) tips with the foot; its rod stands on the piano's own pedal, `drop` below the lid of the box."""
    I = ins.Instrument('footbox', 0, 1.); g = Geo(); g.box(w, d, h - .012, 'lacred', .010, c=(0, 0, (h - .012) / 2)); g.box(w + .008, d + .008, .030, 'lacred', .007, c=(0, 0, h - .015))
    for x in (-.32 * w, .32 * w): g.box(.020, d + .0105, h + .0012, 'gold', .002, c=(x, 0, (h + .0012) / 2))
    g.box(w + .0105, .020, h * .98, 'gold', .002, c=(0, 0, h * .5)); I.part('case', g)
    q = Geo(); q.slab(spline([(-.026, .012), (.026, .012), (.029, -.5 * plate), (.022, -plate), (0, -plate - .010), (-.022, -plate), (-.029, -.5 * plate)], 60, True), -.007, 0, 'gold', .003)
    for k in range(4): q.box(.040, .0045, .0022, 'felt', .001, c=(0, -plate * (.40 + .15 * k), .0008))
    put(I, 'plate', q, T(x_plate, y_hinge, h + .009)); q = Geo(); q.tube([(0, 0, 0), (0, 0, drop)], .0042, 'gold', 10); q.ball(.0075, 'gold', T(0, 0, 0)); q.ball(.0075, 'gold', T(0, 0, drop)); put(I, 'rod', q, T(x_plate, y_rod, h - drop)); return I
def folder(w, h):
    """a choir folder lying open: w wide, h high. Root: the middle of the spine, X to the singer's right, Y up the page, Z out of the pages towards the singer. Blank pages: no words or notes to be read in the picture"""
    I = ins.Instrument('folder', 0, 1.); g = Geo()
    for sg in (1, -1):
        M = R(-sg * 9., 'Y'); g.box(w / 2, h, .006, 'lacred', .003, M=M, c=(sg * w / 4, 0, -.003)); g.box(w / 2 - .010, h - .012, .007, 'paper', .002, M=M, c=(sg * (w / 4 - .002), 0, .0035))
        for y in (-1, 1): g.box(.022, .022, .0072, 'gold', .002, M=M, c=(sg * (w / 2 - .010), y * (h / 2 - .010), -.0032))
    I.part('case', g); return I
MAKE = dict(footbox=footbox, folder=folder)
