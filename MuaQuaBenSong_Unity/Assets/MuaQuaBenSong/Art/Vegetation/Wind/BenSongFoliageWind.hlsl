#ifndef BEN_SONG_FOLIAGE_WIND_INCLUDED
#define BEN_SONG_FOLIAGE_WIND_INCLUDED

#include "Assets/MuaQuaBenSong/Art/Vegetation/Wind/BenSongFloatingPlants.hlsl"

void BenSongFoliageWind_float(float3 Position, float4 Profile, float Seconds, out float3 Bent)
{
    // Shader Graph supplies the previous time when HDRP renders motion vectors.
    float t = Seconds;
    float3 absoluteWS = GetAbsolutePositionWS(TransformObjectToWorld(Position));
    float3 pivotWS = GetAbsolutePositionWS(TransformObjectToWorld(float3(0, 0, 0)));
    float3 offsetWS;
    if (Profile.w > 1.5)
    {
        offsetWS = BenSongFloatingPlantOffsetWS(Position, absoluteWS, pivotWS, t);
    }
    else if (Profile.w > .5)
    {
        // A tree's trunk and fronds share the same pivot and gust, including across LODs.
        float2 windDirection = normalize(float2(.91, .415));
        float phase = dot(pivotWS.xz, windDirection) * .26;
        float slowGust = sin(.48 * t - .54 * phase + 1.3);
        float tipTravel = Profile.y * sin(.82 * t - phase) + Profile.z * slowGust;
        // Lean farther as a gust builds, then ease back on the same slow beat.
        tipTravel *= 1.24 + .10 * slowGust;
        float rootWeight = smoothstep(.04, .24, Position.y / Profile.x);
        float angle = rootWeight * tipTravel / Profile.x;
        float sine, cosine;
        sincos(angle, sine, cosine);

        // One rotation preserves the crown silhouette. Only the base eases into the lean.
        float3 arm = mul((float3x3)UNITY_MATRIX_M, Position);
        float alongWind = dot(arm.xz, windDirection);
        float travel = arm.y * sine + alongWind * (cosine - 1);
        float rise = arm.y * (cosine - 1) - alongWind * sine;
        offsetWS = float3(windDirection.x * travel, rise, windDirection.y * travel);
    }
    else
    {
        // The terrain tilts some brush instances, so use local height to keep
        // all of their blade roots fixed on the bank. The same bend is applied
        // to co-located stem and leaf vertices, including at LOD boundaries.
        float height = saturate(Position.y / Profile.x);
        float lever = height * height;
        const float2 direction = float2(.91, .415);
        const float2 crossWind = float2(-.415, .91);
        float along = dot(absoluteWS.xz, direction);
        float gust = sin(t * 1.48 - along * .76) + .44 * sin(t * .81 - along * .25 + .7);
        float quiver = sin(t * 3.53 - along * 1.96 + dot(absoluteWS.xz, crossWind) * 1.72);
        float lateral = Profile.y * (.18 + .60 * gust) * lever;
        float flutter = Profile.z * quiver * lever;
        float2 horizontal = direction * lateral + crossWind * flutter;
        float scaleY = length(mul((float3x3)UNITY_MATRIX_M, float3(0, 1, 0)));
        offsetWS = float3(horizontal.x, -.13 * abs(lateral) + .22 * flutter, horizontal.y) * scaleY;
    }
    // Convert only the displacement. Camera-relative rendering therefore
    // cannot introduce translations into the deformed object-space position.
    Bent = Position + mul((float3x3)UNITY_MATRIX_I_M, offsetWS);
}

void BenSongFoliageWind_half(half3 Position, half4 Profile, half Seconds, out half3 Bent)
{
    float3 result;
    BenSongFoliageWind_float(Position, Profile, Seconds, result);
    Bent = result;
}
#endif
