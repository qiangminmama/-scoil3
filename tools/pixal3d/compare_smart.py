"""Compare smart meshes at identical source vertices in world space via Blender."""
import bpy, json, sys, random
from mathutils.bvhtree import BVHTree

def load(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    return max((obj for obj in bpy.context.scene.objects if obj.type=='MESH'),key=lambda o:len(o.data.polygons))

def compare(path, points):
    obj=load(path)
    matrix=obj.matrix_world
    verts=[matrix@v.co for v in obj.data.vertices]
    polys=[tuple(p.vertices) for p in obj.data.polygons]
    tree=BVHTree.FromPolygons(verts,polys)
    distances=[tree.find_nearest(p)[3] for p in points]
    welded={}
    vertex=[welded.setdefault(tuple(v),len(welded)) for v in verts]
    edges={}
    for f in polys:
        for a,b in zip(f,f[1:]+f[:1]):
            key=tuple(sorted((vertex[a],vertex[b])))
            edges[key]=edges.get(key,0)+1
    def summary(data):
        data=sorted(data)
        return dict(mean=sum(data)/len(data)/extent,p95=data[int(.95*len(data))]/extent)
    return dict(faces=len(polys),boundary=sum(n==1 for n in edges.values()),
        nonManifold=sum(n>2 for n in edges.values()),all=summary(distances),
        top=summary([d for p,d in zip(points, distances) if p.z>top]))

source,old,new=sys.argv[sys.argv.index('--')+1:]
obj=load(source)
extent=max(obj.dimensions)
ids=random.Random(217).sample(range(len(obj.data.vertices)),min(60000,len(obj.data.vertices)))
matrix=obj.matrix_world
points=[matrix@obj.data.vertices[i].co for i in ids]
top=sorted(p.z for p in points)[int(.8*len(points))]
report={"samples":len(points),"previous":compare(old,points),"detail":compare(new,points)}
print('METRICS',json.dumps(report),flush=True)
