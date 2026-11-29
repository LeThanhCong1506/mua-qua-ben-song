#ifndef BEN_SONG_FOLIAGE_WIND_INCLUDED
#define BEN_SONG_FOLIAGE_WIND_INCLUDED

#include "Assets/MuaQuaBenSong/Art/Vegetation/Wind/BenSongFloatingPlants.hlsl"

float4 _BenSongCanopyWind;
float4 _BenSongPreviousCanopyWind;
static const float BenSongMinimumLeafWind = .20;

float3 BenSongRotateLeaf(float3 v, float3 q, float w)
{
    return v + 2 * cross(q, cross(q, v) + w * v);
}

float3 BenSongLeanTree(float3 v, float2 direction, float sine, float cosine)
{
    float along = dot(v.xz, direction);
    float3 result = v;
    result.xz += direction * (v.y * sine + along * (cosine - 1));
    result.y = v.y * cosine - along * sine;
    return result;
}

void BenSongFoliageWind_float(float3 Position, float4 Profile, float Seconds,
    float4 Hinge, float3 Normal, float3 Tangent, float4 LeafMotion, float4 PaintedBlade,
    out float3 Bent, out float3 BentNormal, out float3 BentTangent)
{
    // Shader Graph supplies the previous time when HDRP renders motion vectors.
    float t = Seconds;
    float3 absoluteWS = GetAbsolutePositionWS(TransformObjectToWorld(Position));
    float3 pivotWS = GetAbsolutePositionWS(TransformObjectToWorld(float3(0, 0, 0)));
    float3 offsetWS;
    BentNormal = Normal;
    BentTangent = Tangent;
    float4 weather = _BenSongCanopyWind;
#if defined(SHADERPASS_MOTION_VECTORS) && defined(SHADERPASS) && (SHADERPASS == SHADERPASS_MOTION_VECTORS)
    if (t == _LastTimeParameters.x && t != _TimeParameters.x && _BenSongPreviousCanopyWind.w > .5)
        weather = _BenSongPreviousCanopyWind;
#endif
    float2 windDirection = weather.w > .5 ? weather.xy : normalize(float2(.91, .415));
    float strength = weather.w > .5 ? weather.z : 1;
    if (Profile.w > 1.5)
    {
        offsetWS = BenSongFloatingPlantOffsetWS(Position, absoluteWS, pivotWS, t);
    }
    else if (Profile.w > .5)
    {
        // A tree's trunk and fronds share the same pivot and gust, including across LODs.
        float phase = dot(pivotWS.xz, windDirection) * .26;
        float slowGust = sin(.48 * t - .54 * phase + 1.3);
        float tipTravel = Profile.y * sin(.82 * t - phase) + Profile.z * slowGust;
        // Lean farther as a gust builds, then ease back on the same slow beat.
        tipTravel *= (4.6 + slowGust) * strength;
        float rootWeight = smoothstep(.04, .24, Position.y / Profile.x);
        float angle = rootWeight * tipTravel / Profile.x;
        float sine, cosine;
        sincos(angle, sine, cosine);

        // The armature and the blade root inherit exactly the same tree motion.
        float3 arm = mul((float3x3)UNITY_MATRIX_M, Position);
        float3 crownPosition = arm;
        if (LeafMotion.x > 0 && Hinge.w >= 2)
        {
            float weight = saturate(Hinge.w - 2);
            float3 hingeArm = mul((float3x3)UNITY_MATRIX_M, Hinge.xyz);
            float3 hingeWS = pivotWS + hingeArm;
            float along = dot(hingeWS.xz, windDirection);
            float across = dot(hingeWS.xz, float2(-windDirection.y, windDirection.x));

            // Neighbouring sprays feel the same passing gust. A second, broader
            // swell makes the strong strokes intermittent and softens the lulls.
            float envelope = .52 + .27 * slowGust + .21 * sin(1.33*t - .42*along + .18*across);
            float gustLoad = strength * (.28 + .72 * smoothstep(.08, .90, envelope));
            float bladeLoad = max(BenSongMinimumLeafWind, gustLoad);
            // Shared twig hinges carry several blades. A banana or palm hinge carries a single blade.
            float hingeLoad = Profile.w == 1.25 ? max(.10, gustLoad) : bladeLoad;
            float spray = sin(t * LeafMotion.z - .75*along + .21*across + .37*slowGust - .60*weight);

            // The smaller reversal travels down the blade. Duplicate vertices
            // on either side of a texture seam receive the same hinge and phase.
            float seed = dot(Hinge.xyz / Profile.x, float3(19.7, 11.3, 16.1));
            float3 lever = arm - hingeArm;
            bool independent = PaintedBlade.w >= 32 && PaintedBlade.w <= 33.01;
            float3 leafRoot = independent ? mul((float3x3)UNITY_MATRIX_M, PaintedBlade.xyz) : arm;
            float edgeLag = clamp(1.7 * dot((leafRoot - hingeArm).xz, float2(-windDirection.y, windDirection.x)), -.8, .8);
            float flick = sin(t * LeafMotion.w - .49*along + seed + .92*spray - 1.1*weight - edgeLag);
            float bend = weight * hingeLoad * LeafMotion.x * (.23 + .77*spray + .16*flick);
            float roll = weight * hingeLoad * LeafMotion.y * flick;
            float3 bendAxis = float3(windDirection.y, 0, -windDirection.x);
            float3 rollAxis = normalize(float3(hingeArm.x, .24 + .15*sin(seed), hingeArm.z));
            // A single unit quaternion preserves a blade's radius about its
            // attachment even at the peak of a gust. Rotate its shading frame too.
            float3 q = .5 * (bendAxis * bend + rollAxis * roll);
            float w = sqrt(saturate(1 - dot(q,q)));
            float3 restNormal = Normal;
            float3 restTangent = Tangent;
            // Close bamboo sprays have a photographed silhouette and traced tips.
            // The tags distinguish these and the separate woody blades from
            // ordinary meshes where a missing UV channel can alias another UV.
            [branch] if (PaintedBlade.w >= 16 && PaintedBlade.w < 22.29)
            {
                float tipOscillation = sin(t * (LeafMotion.w * 1.08) - .49*along + seed
                                           + .60*spray - .70*weight + (PaintedBlade.w - 16));
                float3 localTravel = PaintedBlade.xyz * (bladeLoad * tipOscillation);
                lever += mul((float3x3)UNITY_MATRIX_M, localTravel);
                float3 localTurn = localTravel / (.015*Profile.x);
                restNormal += cross(localTurn, Normal);
                restTangent += cross(localTurn, Tangent);
            }
            float3 normalWS = TransformObjectToWorldNormal(restNormal, false);
            float3 tangentWS = TransformObjectToWorldDir(restTangent, false);
            [branch] if (independent)
            {
                // Leaf vertices share a petiole and authored midrib. Rotate the
                // entire surface there first, and only then carry it on its twig.
                float reach = saturate(PaintedBlade.w - 32);
                float3 midrib = SafeNormalize(tangentWS);
                float3 wind = float3(windDirection.x, 0, windDirection.y);
                float leafSeed = dot(PaintedBlade.xyz, float3(15.13, 10.73, 18.67))
                               + dot(Tangent, float3(2.37, 3.17, 1.79));
                // The slow stroke tracks the gust. A stronger load gives the
                // faster torsion more weight without jumping oscillator time.
                float stroke = sin(t * LeafMotion.z - .73*along + .45*spray + leafSeed);
                float flutter = sin(t * (LeafMotion.w + 1.35*midrib.y) - .49*along
                                    + leafSeed*1.61 + .7*stroke - .55*reach);
                // A free blade bends more readily than its twig. Ease the extra
                // travel at peak gusts so a broad leaf can still turn edge-on smoothly.
                float leafLoad = bladeLoad / (1 + .60 * max(0, bladeLoad - 1));
                float flex = 1.45 * leafLoad * (.70 + .30*reach) * (.14 + .46*stroke);
                float twist = 1.18 * leafLoad * (.31*stroke + (.12 + .23*saturate(bladeLoad)) * flutter);
                float3 leafQ = .5 * (cross(midrib, wind) * flex + midrib * twist);
                float leafW = sqrt(saturate(1 - dot(leafQ,leafQ)));
                lever = (leafRoot - hingeArm) + BenSongRotateLeaf(arm - leafRoot, leafQ, leafW);
                normalWS = BenSongRotateLeaf(normalWS, leafQ, leafW);
                tangentWS = BenSongRotateLeaf(tangentWS, leafQ, leafW);
            }
            crownPosition = hingeArm + BenSongRotateLeaf(lever, q, w);
            normalWS = BenSongRotateLeaf(normalWS, q, w);
            tangentWS = BenSongRotateLeaf(tangentWS, q, w);
            BentNormal = SafeNormalize(TransformWorldToObjectNormal(BenSongLeanTree(normalWS, windDirection, sine, cosine), false));
            BentTangent = SafeNormalize(TransformWorldToObjectDir(BenSongLeanTree(tangentWS, windDirection, sine, cosine), false));
        }
        offsetWS = BenSongLeanTree(crownPosition, windDirection, sine, cosine) - arm;
    }
    else
    {
        // The terrain tilts some brush instances, so use local height to keep
        // all of their blade roots fixed on the bank. The same bend is applied
        // to co-located stem and leaf vertices, including at LOD boundaries.
        float height = saturate(Position.y / Profile.x);
        float lever = height * height;
        float2 direction = windDirection;
        float2 crossWind = float2(-direction.y, direction.x);
        float along = dot(absoluteWS.xz, direction);
        float gust = sin(t * 1.48 - along * .76) + .44 * sin(t * .81 - along * .25 + .7);
        float quiver = sin(t * 3.53 - along * 1.96 + dot(absoluteWS.xz, crossWind) * 1.72);
        float bladeLoad = max(BenSongMinimumLeafWind, strength);
        float lateral = bladeLoad * Profile.y * (.18 + .60 * gust) * lever;
        float flutter = bladeLoad * Profile.z * quiver * lever;
        float2 horizontal = direction * lateral + crossWind * flutter;
        float scaleY = length(mul((float3x3)UNITY_MATRIX_M, float3(0, 1, 0)));
        offsetWS = float3(horizontal.x, -.13 * abs(lateral) + .22 * flutter, horizontal.y) * scaleY;
    }
    // Convert only the displacement. Camera-relative rendering therefore
    // cannot introduce translations into the deformed object-space position.
    Bent = Position + mul((float3x3)UNITY_MATRIX_I_M, offsetWS);
}

void BenSongFoliageWind_half(half3 Position, half4 Profile, half Seconds,
    half4 Hinge, half3 Normal, half3 Tangent, half4 LeafMotion, half4 PaintedBlade,
    out half3 Bent, out half3 BentNormal, out half3 BentTangent)
{
    float3 position, normal, tangent;
    BenSongFoliageWind_float(Position, Profile, Seconds, Hinge, Normal, Tangent, LeafMotion, PaintedBlade,
        position, normal, tangent);
    Bent = position;
    BentNormal = normal;
    BentTangent = tangent;
}
#endif
