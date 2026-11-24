Shader "BenSong/Oil Wick Flame"
{
    Properties { _Luminance("Flame luminance", Float) = 6800 }
    SubShader
    {
        Tags { "RenderPipeline"="HDRenderPipeline" "Queue"="Transparent-10" "RenderType"="Transparent" "DisableBatching"="True" }
        Pass
        {
            Name "Wick flame"
            Tags { "LightMode"="ForwardOnly" }
            Blend One OneMinusSrcAlpha
            Cull Front
            ZWrite Off
            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Common.hlsl"
            #include "Packages/com.unity.render-pipelines.high-definition/Runtime/ShaderLibrary/ShaderVariables.hlsl"

            CBUFFER_START(UnityPerMaterial)
                float _Luminance;
            CBUFFER_END

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float3 box : TEXCOORD0;
                float3 positionRWS : TEXCOORD1;
                nointerpolation float4 motion : TEXCOORD2;
            };

            Varyings Vert(float3 vertex : POSITION)
            {
                Varyings o;
                o.box = vertex;
                o.positionRWS = TransformObjectToWorld(vertex);
                o.positionCS = TransformWorldToHClip(o.positionRWS);
                float phase = dot(GetAbsolutePositionWS(TransformObjectToWorld(float3(0,0,0))).xz, float2(1.31, 2.17));
                float t = _TimeParameters.x;
                o.motion = float4(sin(4.7*t+phase), sin(9.2*t+1.7*phase), sin(13.9*t+0.4*phase), t+phase);
                return o;
            }

            float4 Frag(Varyings i) : SV_Target
            {
                // Integrate through the little glass-enclosed flame. Its edge, hot
                // mantle and translucent base remain volumetric from above or below.
                float3 toEye = normalize(mul((float3x3)GetWorldToObjectMatrix(), GetWorldSpaceNormalizeViewDir(i.positionRWS)));
                float3 side = step(0, toEye) * 2 - 1;
                float3 lengths = (.5 - side*i.box) / max(abs(toEye), 1e-5);
                float span = min(lengths.x, min(lengths.y, lengths.z));
                const int steps = 18;
                float3 stride = toEye * (span/steps);
                float3 p = i.box + toEye*span - .5*stride;
                float opticalStep = length(stride * float3(1, 1.55, 1)) * 5.6;
                float transmission = 1;
                float3 radiance = 0;
                float height = .87 + dot(i.motion.xyz, float3(.044, .026, .018));
                [loop] for (int sampleIndex=0; sampleIndex<steps; ++sampleIndex, p-=stride)
                {
                    float h = (p.y+.477)/height;
                    if (h<=0 || h>=1) continue;
                    float tip = h*h;
                    float2 axis = tip * float2(.10*i.motion.x + .058*sin(7*h - 5*i.motion.w), .09*i.motion.y + .048*sin(8*h - 4*i.motion.w));
                    float radius = (.054 + .38*sqrt(h)) * pow(abs(1-h), .85);
                    radius *= 1 + tip*(.07*sin(12*h - 8*i.motion.w) + .041*i.motion.z);
                    float radial = length((p.xz-axis)*float2(.87,1.12))/max(.001,radius);
                    float density = (1-smoothstep(.76,1.17,radial)) * smoothstep(0,.055,h);
                    float mantleRadius = .52 + .07*sin(7*h-4.3*i.motion.w);
                    float mantle = 1-smoothstep(.07,.53,abs(radial-mantleRadius));
                    float darkFuel = (1-smoothstep(.04,.24,h))*(1-smoothstep(.24,.69,radial));
                    float hot = smoothstep(.055,.31,h)*(1-smoothstep(.70,1.03,h));
                    float rim = smoothstep(.53,.95,radial);
                    float3 amber = lerp(float3(1.0,.12,.007), float3(1.0,.59,.15), hot*(1-rim)*(.64+.36*mantle));
                    float blue = (1-smoothstep(.045,.20,h)) * smoothstep(.20,.70,radial);
                    float3 emission = lerp(amber,float3(.19,.37,1.),blue) * (1-.81*darkFuel);
                    float amount = density * opticalStep;
                    radiance += transmission * amount * emission * (.36 + .60*mantle + .28*hot) * (1-.40*rim);
                    transmission *= exp2(-.62*amount);
                }
                return float4(radiance * _Luminance * GetCurrentExposureMultiplier(), 1-transmission);
            }
            ENDHLSL
        }
    }
}
