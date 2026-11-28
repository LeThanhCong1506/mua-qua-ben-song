using UnityEditor;
using UnityEngine;

[CustomEditor(typeof(BenSongViewClips))]
public sealed class BenSongViewClipsEditor : Editor
{
    BenSongFirstPersonView view;
    BenSongFirstPersonView.Pose pose;
    float phase = .15f;
    bool preview, advanced;

    public override void OnInspectorGUI()
    {
        serializedObject.Update();
        EditorGUILayout.LabelField("Căn tay (centimét)", EditorStyles.boldLabel);
        Property("rightHandCm", "Tay phải");
        Property("leftHoldCm", "Tay trái khi cầm");
        Property("leftReloadCm", "Tay trái khi nạp");
        advanced = EditorGUILayout.Foldout(advanced, "Vị trí và kích thước đạo cụ", true);
        if (advanced)
        {
            Property("propCm", "Vị trí thân");
            Property("accessoryCm", "Vị trí băng đạn");
            Property("accessoryEuler", "Góc xoay băng đạn");
            Property("accessoryScale", "Tỉ lệ băng đạn");
            Property("sliderTravelCm", "Biên độ cần gạt khi bắn (cm)");
        }
        bool changed = serializedObject.ApplyModifiedProperties();

        var clips = (BenSongViewClips)target;
        var parent = clips.GetComponentInParent<BenSongFirstPersonView>();
        if (!Application.IsPlaying(clips) || !parent)
        {
            EditorGUILayout.HelpBox("Đổi thông số trên prefab để lưu. Trong Play, chọn cụm dưới Main Camera để kéo thanh xem từng khung hình.", MessageType.None);
            return;
        }
        EditorGUI.BeginChangeCheck();
        EditorGUILayout.Space();
        EditorGUILayout.BeginHorizontal();
        if (GUILayout.Button("Xem cầm")) StartPreview(parent, BenSongFirstPersonView.Pose.Hold, .15f);
        if (GUILayout.Button("Xem bắn")) StartPreview(parent, BenSongFirstPersonView.Pose.Fire, .08f);
        if (GUILayout.Button("Xem nạp")) StartPreview(parent, BenSongFirstPersonView.Pose.Reload, .35f);
        if (GUILayout.Button("Xem vào trận")) StartPreview(parent, BenSongFirstPersonView.Pose.Equip, .35f);
        EditorGUILayout.EndHorizontal();
        if (preview)
        {
            phase = EditorGUILayout.Slider("Khung hình (%)", phase * 100f, 0f, 100f) * .01f;
            if (GUILayout.Button("Chạy tiếp")) StopPreview();
        }
        if (EditorGUI.EndChangeCheck() || changed)
        {
            if (preview && view) view.PreviewPose(pose, phase);
        }
    }

    void Property(string name, string label)
    {
        var property = serializedObject.FindProperty(name);
        EditorGUILayout.PropertyField(property, new GUIContent(label, property.tooltip));
    }

    void StartPreview(BenSongFirstPersonView parent, BenSongFirstPersonView.Pose value, float time)
    {
        view = parent;
        pose = value;
        phase = time;
        preview = true;
        view.PreviewPose(pose, phase);
    }

    void StopPreview()
    {
        if (preview && view && Application.IsPlaying(view)) view.ResumePlayback();
        preview = false;
        view = null;
    }

    void OnDisable() => StopPreview();
}
