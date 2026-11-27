using System;
using UnityEngine;
using UnityEngine.SceneManagement;

// The camera stays on its authored transform. A separate upright capsule moves its feet.
[DefaultExecutionOrder(-60)]
public sealed class XemBenSong : MonoBehaviour
{
    public enum Stance { Standing, Crouched, Prone }

    public Transform[] viewpoints;
    [Min(.1f)] public float speed = 3.5f;
    [SerializeField, Range(.25f, 5f)] float mouseSensitivity = 2f;

    const float Radius = .265f;
    const float StandingHeight = 1.76f;
    const float CrouchingHeight = 1.10f;
    const float ProneHeight = .58f;
    const float StandingEye = 1.63f;
    const float Gravity = 20f;
    const float SlideDuration = .66f;

    public bool GameplayInputActive => isActiveAndEnabled && captured && Application.isFocused &&
        Cursor.lockState == CursorLockMode.Locked && captureFrame != Time.frameCount && Time.timeScale > 0f;
    public bool IsSprinting { get; private set; }
    public bool IsSliding => slideLeft > 0f;
    public bool IsGrounded => body && body.enabled && body.isGrounded;
    public float HorizontalSpeed { get; private set; }
    public Stance Posture { get; private set; }
    public string InteractionPrompt { get; private set; } = "";
    public string InteractionNotice => Time.unscaledTime < noticeUntil ? notice : "";

    CharacterController body;
    BenSongFirstPersonView view;
    BenSongPlayerWorld world;
    BenSongFootsteps footsteps;
    Vector3 velocity, slideDirection, authoredStart;
    Quaternion authoredRotation;
    float yaw, pitch, eyeHeight, verticalSpeed, slideLeft;
    float jumpGrace, jumpBuffer, noticeUntil;
    string notice;
    int captureFrame = -1;
    bool captured;

    void Start()
    {
        if (!Application.isEditor)
        {
            var args = Environment.GetCommandLineArgs();
            if (Array.IndexOf(args, "--mqbs-benchmark") >= 0 ||
                Array.IndexOf(args, "--mqbs-benchmark-walk") >= 0) return;
        }
        world = BenSongPlayerWorld.ForScene(gameObject.scene);
        view = GetComponentInChildren<BenSongFirstPersonView>(true);
        var motor = new GameObject("Người chơi");
        SceneManager.MoveGameObjectToScene(motor, gameObject.scene);
        motor.layer = LayerMask.NameToLayer("Ignore Raycast");
        body = motor.AddComponent<CharacterController>();
        body.radius = Radius;
        body.skinWidth = .028f;
        body.minMoveDistance = 0f;
        body.slopeLimit = 50f;
        footsteps = new BenSongFootsteps(gameObject);
        transform.GetPositionAndRotation(out authoredStart, out authoredRotation);
        PlaceAt(authoredStart, authoredRotation);
        if (Application.isFocused) CaptureMouse();
    }

    void OnEnable()
    {
        if (!body) return;
        PlaceAt(transform.position, transform.rotation);
        if (Application.isFocused) CaptureMouse();
    }

    void OnDisable()
    {
        if (body) body.enabled = false;
        ReleaseMouse();
    }

    void OnDestroy()
    {
        if (body) Destroy(body.gameObject);
    }

    void OnApplicationFocus(bool focused)
    {
        if (!focused) ReleaseMouse();
    }

    void CaptureMouse()
    {
        Cursor.lockState = CursorLockMode.Locked;
        Cursor.visible = false;
        captured = true;
        captureFrame = Time.frameCount;
    }

    void ReleaseMouse()
    {
        if (captured)
        {
            footsteps?.Reset();
            Cursor.lockState = CursorLockMode.None;
            Cursor.visible = true;
        }
        captured = false;
        InteractionPrompt = "";
        velocity = Vector3.zero;
        HorizontalSpeed = slideLeft = jumpBuffer = 0f;
        IsSprinting = false;
    }

    void PlaceAt(Vector3 eye, Quaternion rotation)
    {
        footsteps?.Reset();
        body.enabled = false;
        var feet = eye - Vector3.up * StandingEye;
        if (Physics.Raycast(eye + Vector3.up * .05f, Vector3.down, out var hit, 32f,
            Physics.DefaultRaycastLayers, QueryTriggerInteraction.Ignore)) feet = hit.point;
        body.transform.position = feet + Vector3.up * .025f;
        body.height = StandingHeight;
        body.center = .5f * StandingHeight * Vector3.up;
        body.stepOffset = .33f;
        body.enabled = true;
        yaw = rotation.eulerAngles.y;
        pitch = Mathf.DeltaAngle(0f, rotation.eulerAngles.x);
        eyeHeight = StandingEye;
        velocity = Vector3.zero;
        slideLeft = verticalSpeed = jumpBuffer = jumpGrace = HorizontalSpeed = 0f;
        Posture = Stance.Standing;
        IsSprinting = false;
        SetCameraPose();
    }

    void Update()
    {
        if (!body || !body.enabled) return;
        if (Input.GetKeyDown(KeyCode.Escape) || !Application.isFocused || Time.timeScale <= 0f)
        {
            ReleaseMouse();
            return;
        }
        if (!GameplayInputActive)
        {
            if (captureFrame == Time.frameCount) return;
            if (captured) ReleaseMouse();
            if (Input.GetMouseButtonDown(0)) CaptureMouse();
            return;
        }

        // Retain the authored camera bookmarks without consuming ordinary number keys.
        if (Input.GetKey(KeyCode.LeftAlt) && viewpoints != null)
        {
            for (int i = 0; i < Mathf.Min(4, viewpoints.Length); i++)
                if (viewpoints[i] && Input.GetKeyDown((KeyCode)((int)KeyCode.Alpha1 + i)))
                    PlaceAt(viewpoints[i].position, viewpoints[i].rotation);
        }
        bool precise = view && view.WantsPrecision;
        float sensitivity = mouseSensitivity * (precise ? .68f : 1f);
        yaw += Input.GetAxisRaw("Mouse X") * sensitivity;
        pitch = Mathf.Clamp(pitch - Input.GetAxisRaw("Mouse Y") * sensitivity, -85f, 85f);
        var axes = new Vector2(Input.GetAxisRaw("Horizontal"), Input.GetAxisRaw("Vertical"));
        MovePlayer(axes, Input.GetKey(KeyCode.LeftShift) || Input.GetKey(KeyCode.RightShift),
            Input.GetKeyDown(KeyCode.Space), Input.GetKeyDown(KeyCode.C), Input.GetKeyDown(KeyCode.LeftControl),
            precise, Time.deltaTime);
        SetCameraPose();
        UpdateInteraction();
    }

    bool TryStance(Stance desired)
    {
        if (Posture == desired) return true;
        float height = desired == Stance.Standing ? StandingHeight :
            desired == Stance.Crouched ? CrouchingHeight : ProneHeight;
        if (height > body.height)
        {
            var previousTop = body.transform.position + Vector3.up * (body.height - Radius);
            var nextTop = body.transform.position + Vector3.up * (height - Radius);
            if (Physics.CheckCapsule(previousTop + Vector3.up * .015f, nextTop,
                Radius - body.skinWidth, Physics.DefaultRaycastLayers, QueryTriggerInteraction.Ignore)) return false;
        }
        body.stepOffset = desired == Stance.Standing ? .33f : desired == Stance.Crouched ? .20f : .08f;
        body.height = height;
        body.center = Vector3.up * (.5f * height);
        Posture = desired;
        return true;
    }

    void MovePlayer(Vector2 axes, bool sprint, bool jump, bool crouch, bool prone, bool precision, float dt)
    {
        if (dt <= 0f) return;
        Vector3 feet = body.transform.position;
        bool grounded = body.isGrounded;
        bool wading = world && world.InDeepWater(feet);
        if (grounded) jumpGrace = .10f;
        else jumpGrace = Mathf.Max(0f, jumpGrace - dt);
        jumpBuffer = Mathf.Max(0f, jumpBuffer - dt);

        if (wading)
        {
            TryStance(Stance.Standing);
            slideLeft = 0;
        }
        else if (prone)
        {
            slideLeft = 0;
            TryStance(Posture == Stance.Prone ? Stance.Standing : Stance.Prone);
        }
        else if (crouch)
        {
            bool slide = grounded && IsSprinting && HorizontalSpeed > speed * 1.12f;
            if (slide && TryStance(Stance.Crouched))
            {
                slideLeft = SlideDuration;
                slideDirection = velocity.normalized;
            }
            else
            {
                slideLeft = 0;
                TryStance(Posture == Stance.Crouched ? Stance.Standing : Stance.Crouched);
            }
        }
        if (jump)
        {
            if (Posture != Stance.Standing)
            {
                slideLeft = 0;
                TryStance(Stance.Standing);
            }
            else jumpBuffer = .13f;
        }
        bool jumping = jumpBuffer > 0f && jumpGrace > 0f;
        if (jumping)
        {
            verticalSpeed = Mathf.Sqrt(2f * Gravity * (wading ? .48f : .94f));
            jumpBuffer = jumpGrace = 0f;
        }

        Vector3 wish = Quaternion.Euler(0f, yaw, 0f) * Vector3.ClampMagnitude(new Vector3(axes.x, 0, axes.y), 1f);
        IsSprinting = !precision && !wading && !IsSliding && Posture == Stance.Standing &&
            sprint && wish.sqrMagnitude > .04f && grounded;
        float fraction = Posture == Stance.Prone ? .27f : Posture == Stance.Crouched ? .58f :
            wading ? .56f : IsSprinting ? 1.7f : 1f;
        if (precision) fraction *= .68f;
        if (IsSliding)
        {
            float progress = 1f - slideLeft / SlideDuration;
            velocity = slideDirection * speed * Mathf.Lerp(1.9f, .60f, progress);
            slideLeft = grounded ? Mathf.Max(0f, slideLeft - dt) : 0f;
        }
        else velocity = Vector3.MoveTowards(velocity, wish * (speed * fraction), (grounded ? 28f : 8f) * dt);
        if (grounded && verticalSpeed < 0f) verticalSpeed = -2.5f;
        float previousVertical = verticalSpeed;
        verticalSpeed = Mathf.Max(-32f, verticalSpeed - Gravity * dt);
        var next = feet + velocity * dt;
        if (world) next = world.LimitToLandscape(next, Radius);
        var flags = body.Move(next - feet + Vector3.up * (.5f * (previousVertical + verticalSpeed) * dt));
        if ((flags & CollisionFlags.Above) != 0 && verticalSpeed > 0f) verticalSpeed = 0f;
        var travelled = body.transform.position - feet;
        HorizontalSpeed = new Vector2(travelled.x, travelled.z).magnitude / dt;
        footsteps?.Travel(world, body.transform.position, HorizontalSpeed * dt, grounded ? 0f : -verticalSpeed,
            body.isGrounded, IsSliding, IsSprinting, Posture, eyeHeight);
        if (IsSliding && (flags & CollisionFlags.Sides) != 0 && HorizontalSpeed < speed * .28f) slideLeft = 0;
        if (body.transform.position.y < authoredStart.y - 12f) PlaceAt(authoredStart, authoredRotation);
        float targetEye = Posture == Stance.Standing ? StandingEye : Posture == Stance.Crouched ? .97f : .46f;
        eyeHeight = Mathf.Lerp(eyeHeight, targetEye, 1f - Mathf.Exp(-16f * dt));
    }

    void SetCameraPose() => transform.SetPositionAndRotation(body.transform.position + eyeHeight * Vector3.up,
        Quaternion.Euler(pitch, yaw, 0f));

    void UpdateInteraction()
    {
        InteractionPrompt = "";
        if (!world || !view || !world.IsLookingAtBasket(transform)) return;
        InteractionPrompt = "[F]  Lấy tiếp tế trong giỏ";
        if (!Input.GetKeyDown(KeyCode.F)) return;
        int added = view.RefillReserve();
        notice = added > 0 ? $"+{added} đạn dự trữ" : "Đạn dự trữ đã đầy";
        noticeUntil = Time.unscaledTime + 2f;
    }
}
