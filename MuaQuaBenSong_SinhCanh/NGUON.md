# Nguồn asset • Mưa Qua Bến Sông

## Mặt đất và ánh sáng

| Tài nguyên | Tác giả | Dùng trong cảnh | Tệp gốc |
| --- | --- | --- | --- |
| [Brown Mud](https://polyhaven.com/a/brown_mud) | Rob Tuytel | Lối đất và sân nhà | `Textures/Ground/soil/` |
| [Forest Ground 01](https://polyhaven.com/a/forrest_ground_01) | Rob Tuytel | Đất có lá mục dưới tán, rìa đường | `Textures/Ground/grass/` |
| [Mud Forest](https://polyhaven.com/a/mud_forest) | eye-candy.xyz | Bùn ẩm ven sông | `Textures/Ground/mud/` |
| [Industrial Sunset (Pure Sky)](https://polyhaven.com/a/industrial_sunset_puresky) | Sergej Majboroda, Jarod Guest | Ánh chiều và phản chiếu trong bản xem trên web | `Lighting/Chieu_sau_mua.hdr` |
| [Overcast Soil (Pure Sky)](https://polyhaven.com/a/overcast_soil_puresky) | Sergej Majboroda, Jarod Guest | Ảnh bầu trời mây dày 4096 × 2048 dùng cho cảnh Unity trước cơn mưa | `../MuaQuaBenSong_Unity/Assets/MuaQuaBenSong/Art/Lighting/Troi_truoc_con_mua.hdr` |
| [Farmland Overcast](https://polyhaven.com/a/farmland_overcast) | Grzegorz Wronkowski | Bầu trời của bản so sánh trước khi chỉnh | `Lighting/Troi_sau_mua.hdr` |

Mỗi bộ đất gồm bốn ảnh 2K lưu màu bề mặt, hướng pháp tuyến OpenGL, độ nhám và độ cao. Bầu trời cuối chiều dùng bản HDRI 4K. Poly Haven phát hành các tài nguyên này theo [CC0](https://polyhaven.com/license).

## Cây và nhà

- **Vỏ thân và rễ cây bần** dùng bộ ảnh quét [Bark Brown 02](https://polyhaven.com/a/bark_brown_02) của Rob Tuytel, phát hành theo [CC0](https://polyhaven.com/license). Unity dùng ảnh màu và pháp tuyến 2K, cùng ảnh độ che khuất và độ nhám 1K. Ba ảnh gốc nằm trong `../MuaQuaBenSong_Unity/Assets/MuaQuaBenSong/Art/Vegetation/Wind/ban_chua/`.
- **Khóm chuối chủ đạo** được tạo riêng bằng Tripo H3.1 từ một ảnh gốc của dự án. Ảnh nằm tại `References/Tripo_chuoi.png`. Chi phí của lượt dựng này là 55 credit có sẵn. [Tác vụ trong Tripo Studio](https://studio.tripo3d.ai/workspace/generate/af14858a-16ba-4811-a4fb-7bd9dc8d6594)
- **Nhà lá** dùng lại model Tripo từ lượt dựng căn nhà. Tệp gốc nằm tại `../MuaQuaBenSong_Tripo/Models/Nha_La_Mien_Tay_Tripo.glb`.
- **Thực vật phụ** có sáu model riêng gồm cỏ, lúa trổ bông, cói, chuối phụ, tre và dừa. Lá và bông dùng ảnh ImageGen có nền trong suốt trên các mặt cong. Các tệp GLB và [ảnh bộ thực vật](Vegetation/Bo_thuc_vat.jpg) nằm trong thư mục `Vegetation/`. Nhóm này dùng 0 credit Tripo.

## Bản chuối dùng trong cảnh

[Bản Tripo gốc](Vegetation/Chuoi_Tripo.glb) có 1.983.149 tam giác. [Bản đặt trong cảnh](Vegetation/Chuoi_Tripo_LOD.glb) có 69.408 tam giác và giữ cả ba texture 4096 × 4096. Cả hai tệp đều nhúng texture. [Video xoay 360°](Previews/Chuoi_xoay.mp4) được kết xuất trực tiếp từ bản đặt trong cảnh.

## Chi tiết kiến trúc của nhà lá

[Model nhà đã tinh chỉnh](Models/Nha_La_Tinh_Xao.glb) dùng căn nhà Tripo làm thân chính. Mái lá, vách đan, sàn hiên, bậc gỗ, chớp cửa và bộ bản lề được dựng theo kích thước đo trên model. File dùng mét, trục đứng +Y, mặt tiền hướng +Z. Các bộ phận và texture được đóng chung trong GLB.

Gỗ trên ván và cửa dùng ảnh quét [Wood Planks](https://polyhaven.com/a/wood_planks) của Amal Kumar, phát hành theo [CC0](https://polyhaven.com/license). Vật liệu nan đan được tạo cho dự án. Màu của lá lợp được lấy mẫu từ chính mái Tripo.

## Hiệu ứng âm thanh của người chơi

Ba biến thể tiếng bắn được cắt từ bản thu của kurt. Các tiếng chuyển động trong hoạt ảnh nạp được cắt từ bản thu đạo cụ của SpringySpringo. Dự án chuyển các đoạn này thành WAV mono, cân âm lượng và làm ngắn phần đuôi. Cả hai nguồn đều phát hành theo CC0. [Gunshots, kurt](https://opengameart.org/content/gunshots) · [Gun reload sounds, SpringySpringo](https://opengameart.org/content/gun-reload-sounds)

Bước chân trên đất dùng RPG Audio, còn cỏ và sàn gỗ dùng Impact Sounds của Kenney. Âm thanh lội nước cắt từ hai bản thu của Peludo. Các bộ âm thanh đều dùng giấy phép CC0. [Kenney RPG Audio](https://kenney.nl/assets/rpg-audio) · [Kenney Impact Sounds](https://kenney.nl/assets/impact-sounds) · [Water Splash and Sand Footsteps](https://opengameart.org/content/water-splash-and-sand-footsteps)

Hai lớp bổ sung cho âm thanh lội nước dùng bản thu hiện trường CC0 của ryansitz (chuyển động chân, đuôi nước khi bước lên) và Breviceps (mặt vũng nông). [Wading in Shallow Water](https://freesound.org/people/ryansitz/sounds/342932/) · [Step into water puddle / wade](https://freesound.org/people/Breviceps/sounds/450621/)
