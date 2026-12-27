#!/usr/bin/env python3
"""Render STEP files to PNG: shaded B-rep with feature edges, isometric views.

Two views are drawn side by side at the same scale: the part from above, and
the part turned over to show its underside.

usage: render_step.py                      render every .step in this repo
       render_step.py in.step [out.png]    render one file

With no out.png the image is written beside the STEP file. Parts that need
different camera angles are listed in VIEW_OVERRIDES.

Needs: pip install cadquery-ocp vtk pillow
(written against cadquery-ocp 8.0, vtk 9.6, pillow 13)
"""
import argparse
import os
import pathlib
import sys
import tempfile

import vtk
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GCPnts import GCPnts_TangentialDeflection
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from PIL import Image, ImageChops

REPO = pathlib.Path(__file__).resolve().parent.parent

# A view is "x,y,z" (where the camera sits, looking at the part) with an
# optional ":ux,uy,uz" up vector (default +Z).
DEFAULT_VIEWS = ["1,-1,0.8", "1,-1,-0.8:0,0,-1"]
# Keyed by file stem.
VIEW_OVERRIDES = {
    # Seen from the back, so the Y-TOP label and the slot key show.
    "marking_guide_2040_t_top": ["-1,1,0.8", "1,-1,-0.8:0,0,-1"],
}
SUPERSAMPLE = 2


def load_step(path):
    reader = STEPControl_Reader()
    if reader.ReadFile(path) != IFSelect_RetDone:
        sys.exit(f"failed to read {path}")
    reader.TransferRoots()
    return reader.OneShape()


def faces_polydata(shape):
    BRepMesh_IncrementalMesh(shape, 0.01, False, 0.1, True)
    points = vtk.vtkPoints()
    tris = vtk.vtkCellArray()
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            base = points.GetNumberOfPoints()
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i).Transformed(trsf)
                points.InsertNextPoint(p.X(), p.Y(), p.Z())
            flip = face.Orientation() == TopAbs_REVERSED
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                if flip:
                    b, c = c, b
                tris.InsertNextCell(3, (base + a - 1, base + b - 1, base + c - 1))
        exp.Next()
    pd = vtk.vtkPolyData()
    pd.SetPoints(points)
    pd.SetPolys(tris)
    # Points are not shared between B-rep faces, so normals smooth within a
    # face (cylinders, fillets) and stay crisp across face boundaries.
    n = vtk.vtkPolyDataNormals()
    n.SetInputData(pd)
    n.SplittingOff()
    n.ConsistencyOff()
    n.ComputePointNormalsOn()
    n.Update()
    return n.GetOutput()


def edges_polydata(shape):
    points = vtk.vtkPoints()
    lines = vtk.vtkCellArray()
    seen = {}
    fexp = TopExp_Explorer(shape, TopAbs_FACE)
    while fexp.More():
        face = TopoDS.Face(fexp.Current())
        eexp = TopExp_Explorer(face, TopAbs_EDGE)
        while eexp.More():
            edge = TopoDS.Edge(eexp.Current())
            eexp.Next()
            bucket = seen.setdefault(hash(edge), [])
            if any(edge.IsSame(e) for e in bucket):
                continue
            bucket.append(edge)
            # Skip degenerate edges and seams (an edge used twice by the same
            # face, e.g. the stitch line down a cylinder).
            if BRep_Tool.Degenerated_s(edge) or BRep_Tool.IsClosed_s(edge, face):
                continue
            disc = GCPnts_TangentialDeflection(BRepAdaptor_Curve(edge), 0.05, 0.005)
            n = disc.NbPoints()
            if n < 2:
                continue
            ids = []
            for k in range(1, n + 1):
                p = disc.Value(k)
                ids.append(points.InsertNextPoint(p.X(), p.Y(), p.Z()))
            lines.InsertNextCell(len(ids), ids)
        fexp.Next()
    pd = vtk.vtkPolyData()
    pd.SetPoints(points)
    pd.SetLines(lines)
    return pd


def aim(cam, mesh, view, up):
    """Point the camera along -view, centred on the mesh's on-screen extent.

    Returns the half extent (in model units) the view needs to show it all.
    """
    cam.SetFocalPoint(0, 0, 0)
    cam.SetPosition(*view)
    cam.SetViewUp(*up)
    cam.OrthogonalizeViewUp()
    fwd = cam.GetDirectionOfProjection()
    upv = cam.GetViewUp()
    right = (
        fwd[1] * upv[2] - fwd[2] * upv[1],
        fwd[2] * upv[0] - fwd[0] * upv[2],
        fwd[0] * upv[1] - fwd[1] * upv[0],
    )

    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    pts = mesh.GetPoints()
    us, vs, ds = [], [], []
    for i in range(pts.GetNumberOfPoints()):
        q = pts.GetPoint(i)
        us.append(dot(q, right))
        vs.append(dot(q, upv))
        ds.append(dot(q, fwd))
    cu, cv, cd = (min(us) + max(us)) / 2, (min(vs) + max(vs)) / 2, (min(ds) + max(ds)) / 2
    focal = tuple(cu * right[k] + cv * upv[k] + cd * fwd[k] for k in range(3))
    dist = (max(ds) - min(ds)) * 2 + 10
    cam.SetFocalPoint(*focal)
    cam.SetPosition(*(focal[k] - dist * fwd[k] for k in range(3)))
    return max(max(us) - min(us), max(vs) - min(vs)) / 2


def trim(img, pad):
    box = ImageChops.difference(img, Image.new("RGB", img.size, "white")).getbbox()
    img = img.crop(box)
    out = Image.new("RGB", (img.width + 2 * pad, img.height + 2 * pad), "white")
    out.paste(img, (pad, pad))
    return out


def render(shape, out, views, px):
    vtk.vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()

    mesh = faces_polydata(shape)
    fm = vtk.vtkPolyDataMapper()
    fm.SetInputData(mesh)
    fa = vtk.vtkActor()
    fa.SetMapper(fm)
    p = fa.GetProperty()
    p.SetColor(0.66, 0.74, 0.83)
    p.SetAmbient(0.22)
    p.SetDiffuse(0.78)
    p.SetSpecular(0.12)
    p.SetSpecularPower(30)

    em = vtk.vtkPolyDataMapper()
    em.SetInputData(edges_polydata(shape))
    ea = vtk.vtkActor()
    ea.SetMapper(em)
    ea.GetProperty().SetColor(0.10, 0.13, 0.17)
    ea.GetProperty().SetLineWidth(1.4 * SUPERSAMPLE)
    ea.GetProperty().LightingOff()

    ren = vtk.vtkRenderer()
    ren.SetBackground(1, 1, 1)
    ren.AddActor(fa)
    ren.AddActor(ea)
    ren.TwoSidedLightingOn()

    kit = vtk.vtkLightKit()
    kit.SetKeyLightIntensity(0.85)
    kit.SetKeyLightAngle(45, -25)
    kit.SetKeyToFillRatio(1.8)
    kit.SetFillLightAngle(-20, 60)
    kit.SetKeyToHeadRatio(2.2)
    kit.SetKeyToBackRatio(5.0)
    kit.AddLightsToRenderer(ren)

    win = vtk.vtkRenderWindow()
    win.SetOffScreenRendering(1)
    win.SetMultiSamples(8)
    win.SetSize(px * SUPERSAMPLE, px * SUPERSAMPLE)
    win.AddRenderer(ren)

    cam = ren.GetActiveCamera()
    cam.ParallelProjectionOn()

    # Same scale for every view, so the part doesn't change size between them.
    half = max(aim(cam, mesh, v, u) for v, u in views) * 1.04

    panels = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (v, u) in enumerate(views):
            aim(cam, mesh, v, u)
            cam.SetParallelScale(half)
            ren.ResetCameraClippingRange()
            win.Render()
            grab = vtk.vtkWindowToImageFilter()
            grab.SetInput(win)
            grab.SetInputBufferTypeToRGB()
            grab.ReadFrontBufferOff()
            grab.Update()
            path = os.path.join(tmp, f"{i}.png")
            writer = vtk.vtkPNGWriter()
            writer.SetFileName(path)
            writer.SetInputConnection(grab.GetOutputPort())
            writer.Write()
            img = Image.open(path).convert("RGB").resize((px, px), Image.LANCZOS)
            panels.append(trim(img, px // 25))

    width = sum(im.width for im in panels)
    height = max(im.height for im in panels)
    sheet = Image.new("RGB", (width, height), "white")
    x = 0
    for im in panels:
        sheet.paste(im, (x, (height - im.height) // 2))
        x += im.width
    sheet.save(out, optimize=True)
    return sheet.size


def parse_view(s):
    v, _, u = s.partition(":")
    vec = lambda t: tuple(float(x) for x in t.split(","))
    return vec(v), vec(u) if u else (0.0, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", type=pathlib.Path)
    ap.add_argument("png", nargs="?", type=pathlib.Path)
    ap.add_argument("--view", action="append", metavar="x,y,z[:ux,uy,uz]",
                    help="camera position and optional up vector; repeat for more panels")
    ap.add_argument("--px", type=int, default=900, help="pixels for the part's largest on-screen extent")
    a = ap.parse_args()
    if a.step is None:
        jobs = [(p, p.with_suffix(".png")) for p in sorted(REPO.rglob("*.step"))]
    else:
        jobs = [(a.step, a.png or a.step.with_suffix(".png"))]
    for step, png in jobs:
        views = a.view or VIEW_OVERRIDES.get(step.stem, DEFAULT_VIEWS)
        size = render(load_step(str(step)), str(png), [parse_view(v) for v in views], a.px)
        print(f"wrote {png} {size[0]}x{size[1]}")


if __name__ == "__main__":
    main()
