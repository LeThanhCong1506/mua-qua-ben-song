Shader "BenSong/First Person Flash"
{
    Properties
    {
        _Luminance ("Peak luminance", Float) = 12000
        _Phase ("Lobe rotation (radians)", Float) = 0
        _Gain ("Flash envelope", Range(0,1)) = 1
    }
    SubShader
    {
        Tags { "RenderPipeline"="HDRenderPipeline" "RenderType"="Transparent" "Queue"="Transparent+20" "DisableBatching"="True" }
        Pass
        {
            Name "Flash"
            Tags { "LightMode"="ForwardOnly" }
            Blend One One
            ColorMask RGB
            Cull Off
            ZWrite Off
            ZTest LEqual

            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Common.hlsl"
            #include "Packages/com.unity.render-pipelines.high-definition/Runtime/ShaderLibrary/ShaderVariables.hlsl"

            CBUFFER_START(UnityPerMaterial)
                float _Luminance;
                float _Phase;
                float _Gain;
            CBUFFER_END

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
            };

            Varyings Vert(float3 vertex : POSITION, float2 uv : TEXCOORD0)
            {
                Varyings o;
                float3 centerVS = TransformWorldToView(TransformObjectToWorld(float3(0, 0, 0)));
                float3x3 localToWorld = (float3x3)GetObjectToWorldMatrix();
                float width = length(mul(localToWorld, float3(1, 0, 0)));
                float height = length(mul(localToWorld, float3(0, 1, 0)));
                centerVS.xy += vertex.xy * float2(width, height);
                o.positionCS = mul(UNITY_MATRIX_P, float4(centerVS, 1));

                float sine, cosine;
                sincos(_Phase, sine, cosine);
                float2 p = uv * 2 - 1;
                o.uv = float2(cosine*p.x - sine*p.y, sine*p.x + cosine*p.y);
                return o;
            }

            float4 Frag(Varyings i) : SV_Target
            {
                float2 p = i.uv;
                // A fresh asymmetric silhouette for each flash; a small hot centre survives the envelope last.
                float2 q = p + 0.065 * sin(p.yx * float2(7.4, 9.1) + _Phase) * length(p);
                float r = length(q);
                float2 direction = q / max(r, 0.001);
                // Irregular tongues of light, with a wider soft base around the hot core.
                float3 primary = saturate(float3(dot(direction, float2(0.91, 0.42)),
                                                 dot(direction, float2(-0.69, 0.72)),
                                                 dot(direction, float2(-0.27, -0.96))));
                float2 secondary = saturate(float2(dot(direction, float2(-0.95, -0.31)),
                                                   dot(direction, float2(0.75, -0.66))));
                float3 tonguesLength = float3(0.57, 0.42, 0.48) + 0.14 * sin(_Phase + float3(0, 2.1, 4.2));
                float reach = 0.19 + dot(pow(primary, 9.0), tonguesLength)
                                   + dot(pow(secondary, 16.0), float2(0.26, 0.33));
                float tongues = 1 - smoothstep(0.25, 1.0, r / reach);
                float glow = exp2(-12 * dot(p,p)) * (1 - smoothstep(0.65, 0.96, r));
                float core = 1 - smoothstep(0.025, 0.27, r);
                float3 light = float3(1.0, 0.22, 0.035) * (0.28 * tongues + 0.055 * glow)
                             + float3(1.0, 0.87, 0.62) * core;
                return float4(light * _Luminance * _Gain * GetCurrentExposureMultiplier(), 0);
            }
            ENDHLSL
        }
    }
}
