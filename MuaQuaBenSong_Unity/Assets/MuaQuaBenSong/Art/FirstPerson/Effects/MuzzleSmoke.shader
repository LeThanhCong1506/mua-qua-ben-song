Shader "BenSong/First Person Smoke"
{
    Properties
    {
        [NoScaleOffset] _Density ("Wisp density", 2D) = "white" {}
    }
    SubShader
    {
        Tags { "RenderPipeline"="HDRenderPipeline" "RenderType"="Transparent" "Queue"="Transparent" }
        Pass
        {
            Name "Smoke"
            Tags { "LightMode"="ForwardOnly" }
            Blend SrcAlpha OneMinusSrcAlpha
            ColorMask RGB
            Cull Off
            ZWrite Off
            ZTest LEqual

            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Common.hlsl"
            #include "Packages/com.unity.render-pipelines.high-definition/Runtime/ShaderLibrary/ShaderVariables.hlsl"

            TEXTURE2D(_Density);
            SAMPLER(sampler_Density);

            struct Attributes
            {
                float3 position : POSITION;
                float2 uv : TEXCOORD0;
                float4 color : COLOR;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float4 flow : TEXCOORD0;
                float eyeDepth : TEXCOORD1;
                half4 color : COLOR;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings Vert(Attributes input)
            {
                UNITY_SETUP_INSTANCE_ID(input);
                Varyings output;
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                float3 positionWS = TransformObjectToWorld(input.position);
                output.positionCS = TransformWorldToHClip(positionWS);
                output.eyeDepth = -TransformWorldToView(positionWS).z;
                float3 world = GetAbsolutePositionWS(positionWS);
                // Overlapping strips sample the same rising flow at their shared height.
                float height = dot(world, float3(0.37, 4.8, 0.23)) - _TimeParameters.x * 0.21;
                output.flow = float4(input.uv, height, 0.5 + 0.5 * sin(height * 2.7 + _TimeParameters.x * 0.4));
                output.color = input.color;
                return output;
            }

            half4 Frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
                // Bend the shared density field rather than sliding the whole strip.
                float2 uv = input.flow.xz;
                uv.x += .075 * sin(uv.y * 5.6 + _TimeParameters.x * .47);
                half2 masks = SAMPLE_TEXTURE2D(_Density, sampler_Density, uv).rg;
                half brokenEdge = SAMPLE_TEXTURE2D(_Density, sampler_Density,
                    float2(.5 + (uv.x - .5) * .76, uv.y * 1.83 - _TimeParameters.x * .11)).g;
                float endDistance = min(input.flow.y, 1.0 - input.flow.y);
                half density = lerp(masks.r, masks.g, input.flow.w) * (.61 + .54 * brokenEdge)
                    * smoothstep(0.0, .27, endDistance);
                float sceneDepth = LinearEyeDepth(LoadCameraDepth(uint2(input.positionCS.xy)), _ZBufferParams);
                half softContact = saturate((sceneDepth - input.eyeDepth) / .075);
                return half4(input.color.rgb, input.color.a * density * softContact);
            }
            ENDHLSL
        }
    }
}
