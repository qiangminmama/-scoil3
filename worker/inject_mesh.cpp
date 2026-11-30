#include "../../libs/MVS/Common.h"
#include "../../libs/MVS/Scene.h"

using namespace MVS;

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: InjectMesh scene.mvs mesh.ply out.mvs\n";
        return 2;
    }
    Scene scene;
    if (!scene.Load(argv[1])) {
        std::cerr << "failed to load scene\n";
        return 1;
    }
    Mesh mesh;
    if (!mesh.Load(argv[2])) {
        std::cerr << "failed to load mesh\n";
        return 1;
    }
    scene.mesh = mesh;
    if (!scene.Save(argv[3])) {
        std::cerr << "failed to save scene\n";
        return 1;
    }
    return 0;
}
