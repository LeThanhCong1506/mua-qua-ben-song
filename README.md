# Mưa Qua Bến Sông

Dự án Unity 6 HDRP về một bến sông miền Tây trước cơn mưa. Cảnh chính có nhà mái lá, bến xuồng, ruộng lúa và thảm thực vật ven sông.

## Mở dự án

1. Clone repository về máy.
2. Trong Unity Hub, chọn **Add project from disk** và mở thư mục `MuaQuaBenSong_Unity` với Unity **6000.0.50f1**.
3. Chờ Unity khôi phục các package và nhập asset lần đầu. Mở `Assets/MuaQuaBenSong/Scenes/BenSong.unity`, rồi bấm **Play**. Cảnh `NhanVat.unity` dùng để xem nhân vật.

Để xuất game, cài module **Windows Build Support** cho phiên bản Editor trên, sau đó chọn Windows trong **File → Build Profiles**.

## Chơi cảnh Bến Sông

Dùng WASD để di chuyển và chuột để nhìn. Giữ Shift để chạy, Space để nhảy hoặc đứng lên, C để ngồi hoặc trượt lúc đang chạy, Ctrl trái để nằm. Giữ chuột phải để ngắm, nhấn hoặc giữ chuột trái để bắn và nhấn R để nạp. Khi nhìn vào giỏ cạnh nhà ở khoảng cách gần, nhấn F để lấy tiếp tế. F1 hiện bảng phím. Esc thả chuột và một cú nhấp đưa bạn trở lại trò chơi.

## Mã nguồn và asset

Thư mục `MuaQuaBenSong_Unity` chứa mã C#, scene, prefab, animation, model, cấu hình HDRP và dữ liệu bố trí cây. Các thư mục cùng cấp chứa script đồ họa và nguyên liệu dùng trong quy trình chuẩn bị asset. Bạn có thể mở và build bản game đã lưu trực tiếp bằng Unity. Một số script thử nghiệm đồ họa có tham chiếu tới bản xuất Tripo thô hoặc dữ liệu trung gian trên máy tác giả.

Thông tin tác giả, giấy phép và xuất xứ của các asset được ghi trong [tài liệu nguồn](MuaQuaBenSong_SinhCanh/NGUON.md).
