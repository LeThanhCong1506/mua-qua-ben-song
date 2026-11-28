Shader "Hidden/MuaQuaBenSong/DistantSharpen"
{
    SubShader
    {
        Tags { "RenderPipeline" = "HDRenderPipeline" }
        Pass
        {
            Name "Distant Sharpen"
            ZWrite Off ZTest Always Cull Off Blend Off
            HLSLPROGRAM
            #pragma target 4.5
            #pragma only_renderers d3d11 playstation xboxone xboxseries vulkan metal switch
            #pragma vertex Vert
            #pragma fragment Frag
            #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Common.hlsl"
            #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Color.hlsl"
            #include "Packages/com.unity.render-pipelines.high-definition/Runtime/ShaderLibrary/ShaderVariables.hlsl"

            TEXTURE2D_X(_CustomPostProcessInput);
            float _DistantSharpenStrength;
            float _DistantSharpenPaperWhite;

            struct Attributes
            {
                uint vertexID : SV_VertexID;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };
            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                UNITY_VERTEX_OUTPUT_STEREO
            };
            Varyings Vert(Attributes input)
            {
                Varyings output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                output.positionCS = GetFullScreenTriangleVertexPosition(input.vertexID);
                return output;
            }

            #define A_GPU 1
            #define A_HLSL 1
            #include "Packages/com.unity.render-pipelines.core/Runtime/PostProcessing/Shaders/ffx/ffx_a.hlsl"
            AF3 CasLoad(ASU2 coord)
            {
                int2 pixel = clamp(coord, int2(0, 0), int2(_PostProcessScreenSize.xy) - 1);
                return LOAD_TEXTURE2D_X(_CustomPostProcessInput, pixel).rgb;
            }
            void CasInput(inout AF1 r, inout AF1 g, inout AF1 b)
            {
                if (_DistantSharpenPaperWhite > 0)
                {
                    float3 mapped = FastTonemap(float3(r, g, b) / _DistantSharpenPaperWhite);
                    r = mapped.r; g = mapped.g; b = mapped.b;
                }
            }
            #include "Packages/com.unity.render-pipelines.core/Runtime/PostProcessing/Shaders/ffx/ffx_cas.hlsl"

            float ClosestEyeDepth(float2 pixelCS)
            {
                // Depth can retain the render resolution after an upscale. Four gathers
                // cover the 3x3 neighborhood, including both sides of a foreground edge.
                float2 pixel = floor(pixelCS * _PostProcessScreenSize.zw * _ScreenSize.xy);
                uint width, height;
                #if defined(USE_TEXTURE2D_X_AS_ARRAY)
                    uint slices;
                    _CameraDepthTexture.GetDimensions(width, height, slices);
                #else
                    _CameraDepthTexture.GetDimensions(width, height);
                #endif
                float2 texel = rcp(float2(width, height));
                float2 lo = clamp(pixel, 1.0, _ScreenSize.xy - 1.0) * texel;
                float2 hi = clamp(pixel + 1, 1.0, _ScreenSize.xy - 1.0) * texel;
                float4 a = GATHER_RED_TEXTURE2D_X(_CameraDepthTexture, s_point_clamp_sampler, lo);
                float4 b = GATHER_RED_TEXTURE2D_X(_CameraDepthTexture, s_point_clamp_sampler, float2(hi.x, lo.y));
                float4 c = GATHER_RED_TEXTURE2D_X(_CameraDepthTexture, s_point_clamp_sampler, float2(lo.x, hi.y));
                float4 d = GATHER_RED_TEXTURE2D_X(_CameraDepthTexture, s_point_clamp_sampler, hi);
                #if UNITY_REVERSED_Z
                    float4 near4 = max(max(a,b),max(c,d));
                    float depth = max(max(near4.x,near4.y),max(near4.z,near4.w));
                    float ortho = 1.0 - depth;
                #else
                    float4 near4 = min(min(a,b),min(c,d));
                    float depth = min(min(near4.x,near4.y),min(near4.z,near4.w));
                    float ortho = depth;
                #endif
                return unity_OrthoParams.w > 0 ? lerp(_ProjectionParams.y, _ProjectionParams.z, ortho)
                                               : LinearEyeDepth(depth, _ZBufferParams);
            }

            float FoliageSharpenWeight(int2 pixel, float3 center)
            {
                // Use the local patch so a single bright blade cannot switch the weight on and off.
                float3 mean = (center + CasLoad(pixel + int2(-1, 0)) + CasLoad(pixel + int2(1, 0))
                                      + CasLoad(pixel + int2(0, -1)) + CasLoad(pixel + int2(0, 1))) * 0.2;
                if (_DistantSharpenPaperWhite > 0.0)
                    mean /= _DistantSharpenPaperWhite;

                float greenDominance = (mean.g - max(mean.r, mean.b)) / max(mean.g, 1e-4);
                float foliage = smoothstep(0.055, 0.20, greenDominance);
                float luminance = dot(mean, float3(0.2126, 0.7152, 0.0722));
                float shade = 1.0 - smoothstep(0.014, 0.024, luminance);
                return 1.0 - 0.88 * foliage * shade;
            }

            float4 Frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
                uint2 pixel = uint2(input.positionCS.xy);
                float4 source = LOAD_TEXTURE2D_X(_CustomPostProcessInput, pixel);
                float blend = _DistantSharpenStrength * smoothstep(1.0, 3.0, ClosestEyeDepth(input.positionCS.xy));
                if (blend <= 0.0) return source;
                blend *= FoliageSharpenWeight(int2(pixel), source.rgb);

                // Same FidelityFX filter and maximum sharpness as HDRP's CAS resolve.
                // Identical input/output dimensions select the cheaper sharpen-only kernel.
                uint4 constants0, constants1;
                CasSetup(constants0, constants1, 1.0, float2(1,1), float2(1,1));
                float3 sharp;
                CasFilter(sharp.r, sharp.g, sharp.b, pixel, constants0, constants1, true, true);
                if (_DistantSharpenPaperWhite > 0)
                    sharp = FastTonemapInvert(sharp) * _DistantSharpenPaperWhite;
                return float4(lerp(source.rgb, sharp, blend), source.a);
            }
            ENDHLSL
        }
    }
    Fallback Off
}
