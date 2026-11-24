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
    else
    {
        // The terrain tilts some brush instances, so use local height to keep
        // all of their blade roots fixed on the bank. The same bend is applied
        // to co-located stem and leaf vertices, including at LOD boundaries.
        float height = saturate(Position.y / Profile.x);
        float lever = height * height;
        float limb = Profile.w * saturate(length(Position.xz) / Profile.x)
                     * smoothstep(.16, .55, height);
        const float2 direction = float2(.91, .415);
        const float2 crossWind = float2(-.415, .91);
        float along = dot(absoluteWS.xz, direction);
        float gust = sin(t * 1.48 - along * .76) + .44 * sin(t * .81 - along * .25 + .7);
        float quiver = sin(t * 3.53 - along * 1.96 + dot(absoluteWS.xz, crossWind) * 1.72);
        float lateral = Profile.y * (.18 + .60 * gust) * (lever + .48 * limb);
        float flutter = Profile.z * quiver * (lever + limb);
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
