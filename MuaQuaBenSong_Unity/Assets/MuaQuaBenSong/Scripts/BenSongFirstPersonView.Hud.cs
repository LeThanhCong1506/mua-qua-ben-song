using UnityEngine;

public sealed partial class BenSongFirstPersonView
{
    readonly RaycastHit[] surfaceHits = new RaycastHit[12];
    [SerializeField] Material surfaceMark;
    readonly Matrix4x4[] marks = new Matrix4x4[12];
    readonly float[] expiry = new float[12];
    Mesh markQuad;
    int nextMark;
    Vector3 lastSurfacePoint;
    float surfaceUntil;
    bool showControls;
    GUIStyle hudText, promptText, numberText;
    int displayedMagazine = -1, displayedReserve = -1;
    string magazineLabel, reserveLabel;

    void ShowSurfaceContact()
    {
        if (!playerCamera) return;
        Ray ray = playerCamera.ViewportPointToRay(new Vector3(.5f, .5f));
        int count = Physics.RaycastNonAlloc(ray, surfaceHits, 100f, Physics.DefaultRaycastLayers,
            QueryTriggerInteraction.Ignore);
        float nearest = float.PositiveInfinity;
        int nearestIndex = -1;
        surfaceUntil = 0f;
        for (int i = 0; i < count; i++)
        {
            var hit = surfaceHits[i];
            if (hit.distance >= nearest || hit.collider is CharacterController ||
                hit.transform.IsChildOf(playerCamera.transform)) continue;
            nearest = hit.distance;
            nearestIndex = i;
            lastSurfacePoint = hit.point;
            surfaceUntil = Time.time + .13f;
        }
        // Flat marks belong on the rendered terrain or dock geometry, not on rough body proxies.
        if (nearestIndex < 0 || !surfaceMark || !(surfaceHits[nearestIndex].collider is MeshCollider)) return;
        var contact = surfaceHits[nearestIndex];
        if (!markQuad) markQuad = Resources.GetBuiltinResource<Mesh>("Quad.fbx");
        var rotation = Quaternion.FromToRotation(Vector3.forward, contact.normal) *
            Quaternion.AngleAxis(nextMark * 137.5f, Vector3.forward);
        marks[nextMark] = Matrix4x4.TRS(contact.point + contact.normal * .008f, rotation, Vector3.one * .12f);
        expiry[nextMark] = Time.time + 5f;
        nextMark = (nextMark + 1) % marks.Length;
    }

    void DrawSurfaceMarks()
    {
        if (!markQuad || !surfaceMark) return;
        var parameters = new RenderParams(surfaceMark) { camera = playerCamera,
            shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off, receiveShadows = false };
        for (int i = 0; i < marks.Length; i++)
            if (expiry[i] > Time.time) Graphics.RenderMesh(parameters, markQuad, 0, marks[i]);
    }

    void OnGUI()
    {
        if (!Application.isPlaying || !ready || previewing || !navigation || !navigation.isActiveAndEnabled) return;
        if (Event.current.type == EventType.KeyDown && Event.current.keyCode == KeyCode.F1)
        {
            showControls = !showControls;
            Event.current.Use();
        }
        if (Event.current.type != EventType.Repaint) return;
        if (hudText == null)
        {
            hudText = new GUIStyle(GUI.skin.label) { fontSize = 15, alignment = TextAnchor.MiddleRight };
            promptText = new GUIStyle(hudText) { alignment = TextAnchor.MiddleCenter };
            numberText = new GUIStyle(hudText) { fontSize = 31, fontStyle = FontStyle.Bold };
        }
        float scale = Mathf.Clamp(Screen.height / 850f, .78f, 1.6f);
        float w = Screen.width / scale, h = Screen.height / scale;
        Matrix4x4 matrix = GUI.matrix;
        Color oldColor = GUI.color;
        GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1f));
        float x = w * .5f, y = h * .5f;
        if (navigation.GameplayInputActive)
        {
            Rect viewport = playerCamera ? playerCamera.pixelRect : new Rect(0f, 0f, Screen.width, Screen.height);
            float centerX = viewport.center.x / scale;
            float centerY = (Screen.height - viewport.center.y) / scale;
            if (aimWeight < .96f && !navigation.IsSprinting && current != Pose.Reload)
            {
                float gap = 4f + 3f * walkWeight + (current == Pose.Fire ? 2f : 0f);
                Color ink = new Color(.94f, .94f, .89f, .68f * (1f - aimWeight));
                Fill(centerX-gap-4f, centerY-.7f, 4f, 1.4f, ink); Fill(centerX+gap, centerY-.7f, 4f, 1.4f, ink);
                Fill(centerX-.7f, centerY-gap-4f, 1.4f, 4f, ink); Fill(centerX-.7f, centerY+gap, 1.4f, 4f, ink);
            }
            if (surfaceUntil > Time.time && playerCamera)
            {
                Vector3 point = playerCamera.WorldToViewportPoint(lastSurfacePoint);
                if (point.z > 0f)
                {
                    float progress = (surfaceUntil - Time.time) / .13f;
                    float size = Mathf.Lerp(4f, 2f, progress);
                    Fill((viewport.x + point.x*viewport.width)/scale-size*.5f,
                        (Screen.height-viewport.y-point.y*viewport.height)/scale-size*.5f, size, size,
                        new Color(1f, .89f, .68f, progress));
                }
            }
            if (aimWeight > 0f && !navigation.IsSprinting && current != Pose.Reload)
            {
                float opacity = Mathf.SmoothStep(0f, 1f, aimWeight);
                float rim = Mathf.Max(1.8f, 1f + 1f / scale);
                Fill(centerX-rim, centerY-rim, 2f*rim, 2f*rim, new Color(.06f, .06f, .05f, .85f*opacity));
                Fill(centerX-1f, centerY-1f, 2f, 2f, new Color(1f, .98f, .88f, opacity));
            }
            string prompt = string.IsNullOrEmpty(navigation.InteractionNotice) ?
                navigation.InteractionPrompt : navigation.InteractionNotice;
            if (!string.IsNullOrEmpty(prompt))
                Label(new Rect(x-250f, y+30f, 500f, 30f), prompt, promptText);
        }
        else Label(new Rect(x-260f, y+25f, 520f, 32f), "Bấm chuột vào trò chơi để tiếp tục", promptText);

        if (displayedMagazine != Magazine || displayedReserve != Reserve)
        {
            displayedMagazine = Magazine; displayedReserve = Reserve;
            magazineLabel = Magazine.ToString("00"); reserveLabel = "/  " + Reserve;
        }
        Label(new Rect(w-150f, h-72f, 75f, 47f), magazineLabel, numberText);
        Label(new Rect(w-72f, h-63f, 47f, 36f), reserveLabel, hudText);
        string ammoHint = current == Pose.Reload ? "Đang nạp…" :
            Magazine == 0 ? (Reserve > 0 ? "R   Nạp đạn" : "Tìm giỏ tiếp tế") : "";
        if (ammoHint.Length > 0) Label(new Rect(w-255f, h-98f, 229f, 28f), ammoHint, hudText);
        Label(new Rect(17f, h-44f, 110f, 27f), "F1   Điều khiển", promptText);
        if (showControls)
        {
            Fill(18f, h-170f, 350f, 122f, new Color(.04f, .05f, .045f, .83f));
            Label(new Rect(27f, h-165f, 330f, 110f),
                "WASD   Di chuyển     Shift   Chạy\nSpace   Nhảy     C   Ngồi / trượt     Ctrl   Nằm\nChuột phải   Ngắm     Chuột trái   Bắn\nR   Nạp     F   Tương tác     Esc   Thả chuột", promptText);
        }
        GUI.color = oldColor;
        GUI.matrix = matrix;
    }

    static void Fill(float x, float y, float w, float h, Color color)
    {
        GUI.color = color;
        GUI.DrawTexture(new Rect(x,y,w,h), Texture2D.whiteTexture);
    }

    static void Label(Rect rect, string value, GUIStyle style)
    {
        rect.position += Vector2.one;
        GUI.color = new Color(0f, 0f, 0f, .9f); GUI.Label(rect,value,style);
        rect.position -= Vector2.one;
        GUI.color = Color.white; GUI.Label(rect,value,style);
    }
}
