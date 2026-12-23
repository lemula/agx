Shader "ShantuiYard/OverheadDepth" {
    SubShader {
        Pass {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"
            struct In { float4 vertex: POSITION; UNITY_VERTEX_INPUT_INSTANCE_ID };
            struct Out { float4 pos: SV_POSITION; float depth: TEXCOORD0; };
            Out vert(In v) {
                UNITY_SETUP_INSTANCE_ID(v);
                Out o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.depth = -UnityObjectToViewPos(v.vertex).z;
                return o;
            }
            float frag(Out i) : SV_Target { return i.depth; }
            ENDCG
        }
    }
}
