#include "material.hh"
#include "texture.hh"

namespace tr
{

bool material::potentially_transparent() const
{
    // MASK must reach any-hit even with alpha=1 (cutoff may exceed 1).
    return alpha_mask || transmittance > 0.0f || albedo_factor.a < 1.0f ||
        (albedo_tex.first && albedo_tex.first->potentially_transparent());
}

}
