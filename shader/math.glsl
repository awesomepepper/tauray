#ifndef MATH_GLSL
#define MATH_GLSL

#define M_PI 3.14159265359
#define M_1_SQRT3 0.57735026918962576451
#define SQRT2 1.41421356237
#define SQRT3 1.73205080756
#define GOLDEN_RATIO 1.61803398874989484820
#define FLT_MAX 3.402823466e+38
// The exact 2^-32 rounds the largest uint to 1.0f after uint-to-float
// conversion.  Use the next lower float so all generated uniforms stay in the
// half-open interval [0, 1), as required by discrete selections and PDFs.
#define INV_UINT32_MAX 2.3283062977608182e-10f

// Ordered comparisons are false for NaN, and +/-infinity lies outside the
// finite float range.  These forms preserve the old isnan/isinf contract while
// compiling to substantially less control flow when used in shader hot paths.
bool finite_value(float value)
{
    return abs(value) <= FLT_MAX;
}

bool finite_value(vec2 value)
{
    return all(lessThanEqual(abs(value), vec2(FLT_MAX)));
}

bool finite_value(vec3 value)
{
    return all(lessThanEqual(abs(value), vec3(FLT_MAX)));
}

bool finite_value(vec4 value)
{
    return all(lessThanEqual(abs(value), vec4(FLT_MAX)));
}

vec3 create_tangent(vec3 normal)
{
    vec3 major;
    if(abs(normal.x) < M_1_SQRT3) major = vec3(1,0,0);
    else if(abs(normal.y) < M_1_SQRT3) major = vec3(0,1,0);
    else major = vec3(0,0,1);

    return normalize(cross(normal, major));
}

// Creates an arbitrary but valid tangent space. Not suitable for normal
// mapping, good for some isotropic shading calculations.
// 'normal' must be normalized.
// In the created tangent space, normal corresponds to the Z axis.
mat3 create_tangent_space(vec3 normal)
{
    vec3 tangent = create_tangent(normal);
    vec3 bitangent = cross(normal, tangent);
    return mat3(tangent, bitangent, normal);
}

vec3 orthogonalize(vec3 a, vec3 b)
{
    return normalize(b - dot(a, b) * a);
}

mat3 orthogonalize(mat3 m)
{
    m[0] = normalize(m[0] - dot(m[0], m[2]) * m[2]);
    m[1] = cross(m[2], m[0]);
    return m;
}

uint find_bit_by_cardinality(uint r, uint v)
{
    uint c = 0;
    uvec4 parts = uvec4(v, v>>8u, v>>16u, v>>24u)&0xFFu;
    ivec4 bits = bitCount(parts);

    if(r >= bits.x + bits.y) { c += 16; r -= bits.x + bits.y; bits.x = bits.z; }
    if(r >= bits.x) { c += 8; r -= bits.x;}

    parts = (uvec4(v, v>>2u, v>>4u, v>>6u)>>c)&0x3u;
    bits = bitCount(parts);

    if(r >= bits.x + bits.y) { c += 4; r -= bits.x + bits.y; bits.x = bits.z;}
    if(r >= bits.x) { c += 2; r -= bits.x;}
    if(r >= ((v >> c)&1)) { c++; }

    return c;
}

uint find_bit_by_cardinality(uint bit, uvec4 mask)
{
    ivec4 count = bitCount(mask);
    uint low = count.x;
    uint i = 0;
    if(bit >= count.x + count.y) { bit -= count.x + count.y; i = 2; low = count.z; }
    if(bit >= low) { bit -= low; i++; }
    return i * 32u + find_bit_by_cardinality(bit, mask[i]);
}

// https://www.pcg-random.org/
uint pcg(inout uint seed)
{
    seed = seed * 747796405u + 2891336453u;
    seed = ((seed >> ((seed >> 28) + 4)) ^ seed) * 277803737u;
    seed = (seed >> 22) ^ seed;
    return seed;
}

// http://www.jcgt.org/published/0009/03/02/
uvec2 pcg2d(inout uvec2 seed)
{
    seed = seed * 1664525u + 1013904223u;
    seed += seed.yx * 1664525u;
    seed = (seed >> 16) ^ seed;
    seed += seed.yx * 1664525u;
    seed = (seed >> 16) ^ seed;
    return seed;
}

// http://www.jcgt.org/published/0009/03/02/
uvec3 pcg3d(inout uvec3 seed)
{
    seed = seed * 1664525u + 1013904223u;
    seed += seed.yzx * seed.zxy;
    seed = (seed >> 16) ^ seed;
    seed += seed.yzx * seed.zxy;
    return seed;
}

// http://www.jcgt.org/published/0009/03/02/
uvec4 pcg4d(inout uvec4 seed)
{
    seed = seed * 1664525u + 1013904223u;
    seed += seed.yzxy * seed.wxyz;
    seed = (seed >> 16) ^ seed;
    seed += seed.yzxy * seed.wxyz;
    return seed;
}

uvec4 pcg1to4(inout uint seed)
{
    uvec4 seed4 = seed+uvec4(0,1,2,3);
    pcg4d(seed4);
    seed = seed4.x;
    return seed4;
}

#include "sobol_lookup_table.glsl"

// Returns in groups of 4 dimensions. 'bounce' defines the bounce.
uvec4 generate_sobol_sample(uint index, uint bounce)
{
    // We determined that using this function is actually faster than
    // precalculating the sobol values in a buffer, at least on a 3090.
    uvec4 x = uvec4(0);
    if(bounce >= MAX_SOBOL_BOUNCES)
    {
        x = uvec4(index, bounce, bounce * index, 0);
        return pcg4d(x);
    }

    // XOR is order-independent, so visit only the set bits.  This preserves
    // all 32 direction numbers (including bit 31) without scanning the zero
    // bits between the least- and most-significant set bits.
    uint remaining = index;
    while(remaining != 0u)
    {
        int bit = findLSB(remaining);
        x ^= sobol_lookup_table[bounce * 32 + bit];
        remaining &= remaining - 1u;
    }

    /*
    // This variant seems to be slower on 2080 ti
    for(int bit = 0; bit < 32; bit++)
    {
        uint mask = (index >> bit) & 1u;
        x ^= mask * sobol_lookup_table[bounce * 32 + bit];
    }
    */
    return x;
}

uint get_permutation_n(int n, uint permutation, uint dimension)
{
    uint res = 0;
    for(int i = n-1; i >= 0; --i)
    {
        uint q = permutation % (n-i);
        permutation /= n-i;
        if(i == dimension) res = q;
        if(dimension > i) res += uint(res >= q);
    }
    return res;
}

uvec4 owen_scramble_2d(uvec4 x, uvec4 seed)
{
    x = bitfieldReverse(x);
    // https://psychopath.io/post/2021_01_30_building_a_better_lk_hash
    x ^= x * 0x3D20ADEAu;
    x += seed;
    x *= (seed >> 16u) | 1u;
    x ^= x * 0x05526C56u;
    x ^= x * 0x53A22864u;
    x = bitfieldReverse(x);
    return x;
}

uint owen_scramble_4d(uint x, uint seed)
{
    uint result = 0;
    for(uint i = 0; i < 32; i += 2)
    {
        uvec2 s = uvec2(seed, x & ((~3u)<<i));
        result |= get_permutation_n(4, pcg2d(s).x % 24u, (x >> i) & 3u) << i;
    }
    return result;
}

uint owen_scramble_8d(uint x, uint seed)
{
    uint result = 0;
    for(uint i = 0; i < 32; i += 3)
    {
        uvec2 s = uvec2(seed, x & ((~7u)<<i));
        result |= get_permutation_n(8, pcg2d(s).x % 40320u, (x >> i) & 7u) << i;
    }
    return result;
}

// Uniformly samples a disk, but strategically mapped for preserving
// stratification better.
vec2 sample_concentric_disk(vec2 u)
{
    vec2 uo = 2.0f * u - 1.0f;
    vec2 abs_uo = abs(uo);

    if(max(abs_uo.x, abs_uo.y) <= 1e-20f)
        return vec2(0.0f);

    vec2 rt = (abs_uo.x > abs_uo.y) ?
        vec2(uo.x, M_PI/4 * (uo.y / uo.x)) :
        vec2(uo.y, M_PI/2 - M_PI/4 * (uo.x / uo.y));
    return rt.x * vec2(cos(rt.y), sin(rt.y));
}

float sample_blackman_harris(float u)
{
    bool flip = u > 0.5;
    u = flip ? 1 - u : u;
    vec4 v = vec4(-0.33518669f, -0.51620529f, 1.87406934f, -0.66315464f) *
        pow(vec4(u), vec4(0.5f, 0.3333333333f, 0.25f, 0.2f));
    float s = 0.29627329f * u + v.x + v.y + v.z + v.w;
    return flip ? 1 - s : s;
}

vec2 sample_blackman_harris_concentric_disk(vec2 u)
{
    vec2 uo = 2.0f * u - 1.0f;
    vec2 abs_uo = abs(uo);

    if(max(abs_uo.x, abs_uo.y) <= 1e-20f)
        return vec2(0.0f);

    vec2 rt = (abs_uo.x > abs_uo.y) ?
        vec2(u.x, M_PI/4 * (uo.y / uo.x)) :
        vec2(u.y, M_PI/2 - M_PI/4 * (uo.x / uo.y));
    return (2.0f * sample_blackman_harris(rt.x) - 1.0f) * vec2(cos(rt.y), sin(rt.y));
}

vec2 sample_ring(vec2 u, float min_dist, float width)
{
    vec2 uo = 2.0f * u - 1.0f;
    vec2 abs_uo = abs(uo);

    if(max(abs_uo.x, abs_uo.y) <= 1e-20f)
        return vec2(max(min_dist, 0.0f), 0.0f);

    vec2 rt = (abs_uo.x > abs_uo.y) ?
        vec2(uo.x, M_PI/4 * (uo.y / uo.x)) :
        vec2(uo.y, M_PI/2 - M_PI/4 * (uo.x / uo.y));
    // The concentric square-to-disk map gives |rt.x|^2 uniformly in [0, 1].
    // Remap squared radius to [min_dist^2, max_dist^2] so the annulus has a
    // uniform area density. The former linear offset over-sampled its inner
    // edge; its coarse centre guard also created a measurable point mass.
    float inner = max(min_dist, 0.0f);
    float outer = inner + max(width, 0.0f);
    float radius = sqrt(mix(
        inner * inner, outer * outer, rt.x * rt.x
    ));
    rt.x = sign(rt.x) * radius;
    return rt.x * vec2(cos(rt.y), sin(rt.y));
}

uint morton_2d(uvec2 x)
{
    x &= 0x0000ffff;
    x = (x ^ (x << 8u)) & 0x00ff00ffu;
    x = (x ^ (x << 4u)) & 0x0f0f0f0fu;
    x = (x ^ (x << 2u)) & 0x33333333u;
    x = (x ^ (x << 1u)) & 0x55555555u;
    return x.x + 2u * x.y;
}

uint morton_3d(uvec3 x)
{
    x &= 0x000003ffu;
    x = (x ^ (x << 16u)) & 0xff0000ffu;
    x = (x ^ (x << 8u)) & 0x0300f00fu;
    x = (x ^ (x << 4u)) & 0x030c30c3u;
    x = (x ^ (x << 2u)) & 0x09249249u;
    return x.x + 2u * x.y + 4u * x.z;
}

// Based on CC0 code from https://gist.github.com/juliusikkala/1b2d9cee959c16c7c7ccc9cb6fb50754
vec2 sample_regular_polygon(vec2 u, float angle, uint sides)
{
    float side = floor(u.x * sides);
    u.x = fract(u.x * sides);
    float side_radians = (2.0f*M_PI)/sides;
    float a1 = side_radians * side + angle;
    float a2 = side_radians * (side + 1) + angle;
    vec2 b = vec2(sin(a1), cos(a1));
    vec2 c = vec2(sin(a2), cos(a2));
    u = u.x+u.y > 1 ? 1 - u : u;
    return b * u.x + c * u.y;
}

vec3 sample_cosine_hemisphere(vec2 u)
{
    vec2 d = sample_concentric_disk(u);
    return vec3(d, sqrt(max(0, 1 - dot(d, d))));
}

float pdf_cosine_hemisphere(vec3 dir)
{
    return max(dir.z, 0.0) * (1.0/M_PI);
}

vec3 sample_sphere(vec2 u)
{
    float cos_theta = 2 * u.x - 1;
    float sin_theta = sqrt(1.0f - cos_theta * cos_theta);
    float phi = u.y * 2 * M_PI;
    return vec3(
        cos(phi) * sin_theta,
        sin(phi) * sin_theta,
        cos_theta
    );
}

vec3 sample_hemisphere(vec2 u)
{
    float cos_theta = u.x;
    float sin_theta = sqrt(1.0f - cos_theta * cos_theta);
    float phi = u.y * 2 * M_PI;
    return vec3(
        cos(phi) * sin_theta,
        sin(phi) * sin_theta,
        cos_theta
    );
}

vec3 sample_blackman_harris_ball(vec3 u)
{
    vec3 v = sample_sphere(u.xy);
    float r = pow(abs(2.0f * sample_blackman_harris(u.z) - 1.0f), 1.0f/3.0f);
    return r * v;
}

vec3 even_sample_sphere(int sample_index, int sample_count, vec2 off)
{
    float o = (float(sample_index)+off.x) * 0.38196601125;
    return sample_sphere(vec2((float(sample_index) + off.y)/float(sample_count), o));
}

// Fast path for sampling code that has already established finite u in [0,1),
// a finite unit direction, and a cutoff in [-1,1]. Keep the final cone/output
// check here because the tangent-space transform itself introduces rounding.
vec3 sample_cone_trusted(vec2 u, vec3 dir, float cos_theta_min)
{
    float cos_theta = mix(1.0f, cos_theta_min, u.x);
    float sin_theta = sqrt(max(1.0f - cos_theta * cos_theta, 0.0f));
    float phi = u.y * 2.0f * M_PI;
    vec3 o = create_tangent_space(dir) * vec3(
        cos(phi) * sin_theta,
        sin(phi) * sin_theta,
        cos_theta
    );
    // The tangent space transform introduces some numeric inaccuracy, which can
    // cause sampled rays to be outside of the cone. That is never allowed, we
    // fix it by just returning the original direction in those cases. Since
    // it's just caused by numeric inaccuracies, the bias caused by this should
    // be insignificant ;)
    return !finite_value(o) || dot(o, dir) <= cos_theta_min ? dir : o;
}

vec3 sample_cone(vec2 u, vec3 dir, float cos_theta_min)
{
    float dir_length2 = dot(dir, dir);
    if(!(dir_length2 > 1e-20f && dir_length2 <= FLT_MAX) ||
       !finite_value(u) ||
       !finite_value(cos_theta_min))
        return vec3(0.0f);

    dir *= inversesqrt(dir_length2);
    u = clamp(u, vec2(0.0f), vec2(0.99999994f));
    cos_theta_min = clamp(cos_theta_min, -1.0f, 1.0f);
    return sample_cone_trusted(u, dir, cos_theta_min);
}

vec3 sample_triangle_area(vec2 u, vec3 A, vec3 B, vec3 C)
{
    float alpha = u.x;
    float beta = u.y;
    if(alpha+beta > 1)
    {
        alpha = 1 - alpha;
        beta = 1 - beta;
    }
    float gamma = 1-beta-alpha;
    return alpha * A + beta * B + gamma * C;
}

float determinant_accurate(vec3 nA, vec3 nB, vec3 nC)
{
    float div = inversesqrt(2.0f * abs(nB.x) + 2.0f);
    float e = nB.x > 0 ? div : -div;
    vec3 h = nB * div + vec3(e, 0, 0);

    vec3 a = nA - 2.0f * h * dot(h, nA);
    vec3 c = nC - 2.0f * h * dot(h, nC);
    return abs(a.y * c.z - c.y * a.z);
}

// https://momentsingraphics.de/Siggraph2021.html
vec3 sample_spherical_triangle(
    vec2 xi, vec3 A, vec3 B, vec3 C,
    float min_solid_angle, out float pdf
){
    pdf = 0.0f;
    float length2_A = dot(A, A);
    float length2_B = dot(B, B);
    float length2_C = dot(C, C);
    // Each length-squared range test also rejects NaN/infinite components in
    // its source vector, so separate component-wise checks would be redundant.
    if(!(length2_A > 1e-20f && length2_A <= FLT_MAX) ||
       !(length2_B > 1e-20f && length2_B <= FLT_MAX) ||
       !(length2_C > 1e-20f && length2_C <= FLT_MAX))
        return vec3(0.0f);

    vec3 nA = normalize(A);
    vec3 nB = normalize(B);
    vec3 nC = normalize(C);

    float dAB = dot(nA, nB);
    float dBC = dot(nB, nC);
    float dAC = dot(nA, nC);

    float div = inversesqrt(2.0f * abs(nB.x) + 2.0f);
    float e = nB.x > 0 ? div : -div;
    vec3 h = nB * div + vec3(e, 0, 0);

    vec3 a = nA - 2.0f * h * (dAB * div + e * nA.x);
    vec3 c = nC - 2.0f * h * (dBC * div + e * nC.x);
    float G0 = abs(a.y * c.z - c.y * a.z);
    float G1 = dAC + dBC;
    float G2 = 1.0f + dAB;

    float solid_angle = 2.0f * atan(G0, G1 + G2);
    if(!(solid_angle > max(min_solid_angle, 1e-7f) &&
         solid_angle <= FLT_MAX))
        return vec3(0.0f);
    pdf = 1.0f / solid_angle;
    float chosen_split = xi.x * solid_angle * 0.5;
    vec3 r = (G0 * cos(chosen_split) - G1 * sin(chosen_split)) * nA + G2 * sin(chosen_split) * nC;

    float r_length2 = dot(r, r);
    if(!(r_length2 > 1e-20f && r_length2 <= FLT_MAX))
    {
        pdf = 0.0f;
        return vec3(0.0f);
    }
    vec3 Ch = 2.0f * dot(nA, r) * r / r_length2 - nA;
    float d = clamp(dot(Ch, nB), -1.0f, 1.0f);
    float z = clamp(1.0f - xi.y + d * xi.y, -1.0f, 1.0f);
    float st_denominator = 1.0f - d * d;
    if(st_denominator <= 1e-12f)
        return nB;
    float st = sqrt(max(1.0f - z * z, 0.0f) / st_denominator);
    vec3 result = (z - st * d) * nB + st * Ch;
    float result_length2 = dot(result, result);
    if(!(result_length2 > 1e-20f && result_length2 <= FLT_MAX))
    {
        pdf = 0.0f;
        return vec3(0.0f);
    }
    return result * inversesqrt(result_length2);
}

// Caution: all input vectors must be normalized!
float spherical_triangle_solid_angle(
    vec3 nA, vec3 nB, vec3 nC
){
    // The only caller normalizes vectors after rejecting invalid lengths.
    float result = 2.0f * atan(
        determinant_accurate(nA, nB, nC),
        1.0f + (dot(nA,nB)+(dot(nB,nC)+dot(nA,nC)))
    );
    return result > 0.0f && result <= FLT_MAX ? result : 0.0f;
}

float triangle_surface_area(vec3 a, vec3 b, vec3 c)
{
    return 0.5f * length(cross(a-b, a-c));
}

float area_light_pdf(float area, vec3 normal, vec3 view, float dist2)
{
    float denominator = abs(dot(normal, view)) * area;
    if(!(dist2 > 0.0f && dist2 <= FLT_MAX) ||
       !(denominator > 0.0f && denominator <= FLT_MAX))
        return 0.0f;
    float result = dist2 / denominator;
    return finite_value(result) ? result : 0.0f;
}

float triangle_area_pdf(vec3 p, vec3 a, vec3 b, vec3 c)
{
    vec3 normal = cross(a-b, a-c);
    float p_dist2 = dot(p, p);
    float denominator = abs(dot(normal, p));
    // p_dist2 rejects invalid p; denominator rejects an invalid normal.
    if(!(p_dist2 > 0.0f && p_dist2 <= FLT_MAX) ||
       !(denominator > 0.0f && denominator <= FLT_MAX))
        return 0.0f;
    float result = 2.0f * p_dist2 * sqrt(p_dist2) / denominator;
    return finite_value(result) ? result : 0.0f;
}

// Assumes that ray starts from vec3(0)
float ray_plane_intersection_dist(
    vec3 dir, vec3 A, vec3 B, vec3 C
){
    vec3 plane_normal = cross(A-B, A-C);
    float normal_length2 = dot(plane_normal, plane_normal);
    if(!(normal_length2 > 1e-20f && normal_length2 <= FLT_MAX))
        return -1.0f;
    vec4 plane = vec4(plane_normal * inversesqrt(normal_length2), 0.0f);
    plane.w = dot(A, plane.xyz);
    float denominator = dot(plane.xyz, dir);
    if(!finite_value(plane.w) ||
       !(abs(denominator) > 1e-20f && abs(denominator) <= FLT_MAX))
        return -1.0f;
    float result = abs(plane.w / denominator);
    return finite_value(result) ? result : -1.0f;
}

vec3 get_barycentric_coords(vec3 p, vec3 A, vec3 B, vec3 C)
{
    vec3 ba = B - A, ca = C - A, pa = p - A;
    float bb = dot(ba, ba);
    float bc = dot(ba, ca);
    float cc = dot(ca, ca);
    float pb = dot(pa, ba);
    float pc = dot(pa, ca);
    float determinant = bb * cc - bc * bc;
    if(!(abs(determinant) > 1e-20f && abs(determinant) <= FLT_MAX))
        return vec3(-1.0f);
    float denom = 1.0f / determinant;

    vec3 bary;
    bary.y = (cc * pb - bc * pc) * denom;
    bary.z = (bb * pc - bc * pb) * denom;
    bary.x = 1.0f - bary.y - bary.z;
    return finite_value(bary) ? bary : vec3(-1.0f);
}

vec3 view_to_tangent_space(vec3 view, mat3 tbn)
{
    vec3 tview = -view * tbn;
    if(tview.z < 1e-5f)
        tview = vec3(tview.xy, max(tview.z, 1e-5f));
    return normalize(tview);
}

vec2 octahedral_pack(vec3 normal)
{
    float denominator = abs(normal.x) + abs(normal.y) + abs(normal.z);
    if(!(denominator > 1e-20f && denominator <= FLT_MAX))
        return vec2(0.0f);
    normal /= denominator;
    return normal.z >= 0.0 ?
        normal.xy : (1 - abs(normal.yx)) * (step(vec2(0), normal.xy)*2-1);
}

// The caller must guarantee finite packed components. This is useful for
// normalized integer image formats, whose conversion to float cannot produce
// NaN or infinity.
vec3 octahedral_unpack_trusted(vec2 packed_normal)
{
    vec3 normal = vec3(
        packed_normal.x,
        packed_normal.y,
        1 - abs(packed_normal.x) - abs(packed_normal.y)
    );
    normal.xy += clamp(normal.z, -1.0f, 0.0f) * (step(vec2(0), normal.xy) * 2 - 1);
    return normalize(normal);
}

vec3 octahedral_unpack(vec2 packed_normal)
{
    if(!finite_value(packed_normal))
        return vec3(0.0f, 0.0f, 1.0f);
    return octahedral_unpack_trusted(packed_normal);
}

// A low-discrepancy sequence.
vec2 weyl(vec2 u, int i)
{
    return fract(u + vec2(i * ivec2(12664745, 9560333))/exp2(24));
}

float reconnection_shift_jacobian(
    vec3 orig_pos,
    vec3 orig_vertex_pos,
    vec3 orig_vertex_normal,
    vec3 new_pos,
    vec3 new_vertex_pos,
    vec3 new_vertex_normal
){
    vec3 orig_to_vertex = orig_vertex_pos - orig_pos;
    vec3 new_to_vertex = new_vertex_pos - new_pos;
    float orig_to_vertex_len2 = dot(orig_to_vertex, orig_to_vertex);
    float new_to_vertex_len2 = dot(new_to_vertex, new_to_vertex);
    float orig_to_vertex_len = sqrt(orig_to_vertex_len2);
    float new_to_vertex_len = sqrt(new_to_vertex_len2);

    float jacobian = abs(dot(new_vertex_normal, new_to_vertex)) * orig_to_vertex_len2 * orig_to_vertex_len /
        (abs(dot(orig_vertex_normal, orig_to_vertex)) * new_to_vertex_len2 * new_to_vertex_len);

    // Extreme angles can break the jacobian. Those angles also should
    // not reflect light, so we should be able to just skip them.
    return finite_value(jacobian) ? jacobian : 0.0f;
}

float reconnection_shift_half_jacobian(
    vec3 direction,
    float len,
    vec3 vertex_normal
){
    if(len <= 0)
        return 1.0f;
    if(all(equal(vertex_normal, vec3(0))))
        return 1.0f;
    // max() prevents precision issues near grazing angles. Normals may be
    // packed into snorm2x16 at a couple of spots, which is why this is
    // necessary.
    // TODO: 1e-2f is very extreme. 1e-4f would otherwise be OK, but it
    // seems to cause weird fireflies still.
    return max(abs(dot(vertex_normal, direction)), 1e-2f) / (len*len);
}

float mirror_wrap(float x, float low, float high)
{
    float range = high - low;
    if(range <= 0.0f)
        return low;
    x -= low;
    return low + abs(x - 2 * range * round(x/(2*range)));
}

vec2 mirror_wrap(vec2 x, vec2 low, vec2 high)
{
    vec2 range = high - low;
    x -= low;
    vec2 safe_range = max(range, vec2(1.0f));
    vec2 wrapped = low + abs(
        x - 2.0f * safe_range * round(x / (2.0f * safe_range))
    );
    return mix(low, wrapped, greaterThan(range, vec2(0.0f)));
}

int mirror_wrap(int x, int low, int high)
{
    int range = high - low;
    if(range <= 0)
        return low;
    x -= low;
    return low + abs(x - 2 * range * ((x + sign(x) * range)/(2*range)));
}

ivec2 mirror_wrap(ivec2 x, ivec2 low, ivec2 high)
{
    ivec2 range = high - low;
    x -= low;
    ivec2 safe_range = max(range, ivec2(1));
    ivec2 wrapped = low + abs(
        x - 2 * safe_range *
        ((x + sign(x) * safe_range) / (2 * safe_range))
    );
    if(range.x <= 0) wrapped.x = low.x;
    if(range.y <= 0) wrapped.y = low.y;
    return wrapped;
}

float r1_noise(float x)
{
    return fract(x * 0.6180339887498948);
}

vec2 r2_noise(vec2 x)
{
    return fract(x * vec2(0.754877669f, 0.569840296f));
}

vec3 r3_noise(vec3 x)
{
    return fract(x * vec3(0.819172513f, 0.671043606f, 0.549700478f));
}

#endif
