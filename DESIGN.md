---
name: VN-TSR Optical Gantry Workbench
description: Hệ thống nhận diện giao diện Gantry Cao tốc Bắc–Nam & Bàn soi Quang học cho xử lý ảnh số và nhận dạng biển báo Việt Nam.
colors:
  gantry-emerald: "#0b3b2e"
  gantry-deep: "#072920"
  gantry-surface: "#114c3c"
  gantry-border: "#256b57"
  gantry-ivory: "#f0fdf7"
  gantry-mint-muted: "#bce5d6"
  bench-neutral: "#f2f5f3"
  panel-white: "#ffffff"
  well-charcoal: "#141917"
  ink-primary: "#101a17"
  ink-secondary: "#354741"
  border-hairline: "#cad5d0"
  signal-red: "#c81e1e"
  signal-blue: "#0050a8"
  signal-amber: "#92400e"
typography:
  display:
    fontFamily: "Be Vietnam Pro, Segoe UI, system-ui, sans-serif"
    fontSize: "1.5625rem"
    fontWeight: 700
    lineHeight: 1.2
    letterSpacing: "-0.025em"
  headline:
    fontFamily: "Be Vietnam Pro, Segoe UI, system-ui, sans-serif"
    fontSize: "1.1875rem"
    fontWeight: 700
    lineHeight: 1.25
    letterSpacing: "-0.02em"
  title:
    fontFamily: "Be Vietnam Pro, Segoe UI, system-ui, sans-serif"
    fontSize: "1rem"
    fontWeight: 700
    lineHeight: 1.3
  body:
    fontFamily: "Be Vietnam Pro, Segoe UI, system-ui, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "JetBrains Mono, Cascadia Mono, Consolas, monospace"
    fontSize: "0.75rem"
    fontWeight: 600
rounded:
  sm: "6px"
  md: "10px"
  lg: "12px"
spacing:
  xs: "6px"
  sm: "10px"
  md: "16px"
  lg: "20px"
components:
  button-primary:
    backgroundColor: "{colors.gantry-emerald}"
    textColor: "#ffffff"
    rounded: "{rounded.sm}"
    padding: "8px 14px"
  button-secondary:
    backgroundColor: "{colors.panel-white}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.sm}"
    padding: "8px 14px"
  panel-ruled:
    backgroundColor: "{colors.panel-white}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.lg}"
    padding: "14px 16px"
---

# Design System: VN-TSR Optical Gantry Workbench

## Overview

**Creative North Star: "Gantry Cao tốc Bắc–Nam & Bàn soi Quang học"**

Hệ thống thiết kế kết hợp nhận diện biển chỉ dẫn giá long môn cao tốc Việt Nam (`#0b3b2e` xanh lục đậm phản quang trắng) ở thanh điều hướng và lộ trình xử lý với mặt bàn soi quang học trung tính sắc độ (`#f2f5f3` và giếng tối `#141917`) ở vùng làm việc chính. Nhờ đó, người vận hành luôn nắm rõ tiến trình 5 bước xử lý ảnh mà không làm sai lệch cảm nhận màu sắc của mặt nạ HSV hay biển báo QCVN 41:2019.

Hệ thống từ chối các lối mòn giao diện AI phổ biến như thẻ lồng trong thẻ, chữ chuyển sắc gradient, viền một cạnh bên, hay màn hình tối phát sáng neon.

**Key Characteristics:**
- Dải lộ trình 5 trạm (`S0` → `S4`) lấy cảm hứng từ bảng thông tin tuyến cao tốc, cập nhật trực tiếp thông số ms/PSNR.
- Cách ly màu tín hiệu giao thông (đỏ cấm, xanh hiệu lệnh, vàng cảnh báo) nghiêm ngặt bên trong nhãn phân loại và khung ROI.
- Thang chữ cố định tối ưu cho chế độ vận hành công cụ và trình chiếu hội đồng, tự host toàn bộ 30 phân đoạn WOFF2 tiếng Việt để hoạt động ngoại tuyến 100%.

## Colors

Bảng màu chia tách dứt khoát giữa khung điều hướng cao tốc đậm nét, bề mặt bàn soi trung tính không ám màu và ba màu tín hiệu chuẩn QCVN 41:2019.

### Primary
- **Expressway Gantry Emerald** (`#0b3b2e`): Nền thanh tiêu đề chính, nút hành động chính (`Thực thi Pipeline`, `Tải Video`) và đường biểu diễn độ chói sau cân bằng CLAHE.
- **Gantry Deep Pine** (`#072920`): Nền thanh lộ trình 5 bước xử lý ảnh và thanh HUD luồng camera hành trình.

### Secondary
- **Prohibitory Signal Red** (`#c81e1e`): Chỉ dùng cho nhãn nhóm biển báo cấm (`P.*`) và đường kênh đỏ trên biểu đồ Histogram.
- **Mandatory Signal Cobalt** (`#0050a8`): Chỉ dùng cho nhãn nhóm biển hiệu lệnh/chỉ dẫn (`R.*`, `I.*`) và đường kênh xanh lam trên Histogram.
- **Warning Signal Amber** (`#92400e`): Chỉ dùng cho nhãn nhóm biển cảnh báo (`W.*`) và thông báo đang bật chế độ giả lập suy giảm môi trường.

### Neutral
- **Optical Bench Neutral** (`#f2f5f3`): Mặt nền tổng thể của ứng dụng, cân bằng trắng trung tính để đánh giá độ tương phản ảnh.
- **Ruled Panel White** (`#ffffff`): Bề mặt các bảng công cụ phân tách bằng đường kẻ mảnh `#cad5d0`.
- **Light-Trap Well Charcoal** (`#141917`): Giếng tối bao quanh khung ảnh kéo rèm và dải 5 ảnh trung gian để làm nổi bật chi tiết biên Canny và mặt nạ HSV.
- **Pine Charcoal Ink** (`#101a17` / `#354741`): Chữ chính và chữ phụ đạt tỷ lệ tương phản trên `8.5:1` trên nền sáng.

### Named Rules
**The Signal Quarantine Rule.** Đỏ `#c81e1e`, xanh `#0050a8` và hổ phách `#92400e` tuyệt đối không được dùng làm màu trang trí giao diện; chúng chỉ xuất hiện khi mang ngữ nghĩa nhóm biển báo QCVN 41:2019 hoặc kênh phổ màu.

## Typography

**Display & Body Font:** `Be Vietnam Pro` (kèm dự phòng `Segoe UI, system-ui, sans-serif`)
**Label/Mono Font:** `JetBrains Mono` (với `font-variant-numeric: tabular-nums`)

**Character:** `Be Vietnam Pro` đảm bảo dấu tiếng Việt thoáng, rõ nét trên máy chiếu giảng đường, kết hợp `JetBrains Mono` cố định độ rộng chữ số khi thanh trượt và đồng hồ FPS thay đổi liên tục.

### Hierarchy
- **Display** (`700`, `1.5625rem`, `1.2`): Tiêu đề ứng dụng trên giá long môn Gantry.
- **Headline** (`700`, `1.1875rem`, `1.25`): Tiêu đề các khu vực làm việc chính (`h2`).
- **Title** (`700`, `1rem`, `1.3`): Nhóm tham số và tên biển báo phát hiện (`h3`).
- **Body** (`400`, `0.875rem`, `1.5`): Giải thích thuật toán (giới hạn độ rộng dòng `72ch`) và mô tả quy chuẩn giao thông.
- **Label** (`600`, `0.75rem`, `JetBrains Mono`): Mã bước `S0..S4`, chỉ số PSNR/FPS và tọa độ chuẩn hóa YOLO.

## Layout

Giao diện sử dụng khung chứa tối đa `1560px` với lưới 3 cột cân bằng chiều cao (`310px` thanh tham số trái · `1fr` bàn soi quang học trung tâm · `350px` sổ nhận dạng phải) và kệ 6 mẫu cảnh thử nằm ngang bên dưới. Ở độ rộng dưới `1220px`, sổ nhận dạng chuyển xuống hàng dưới; dưới `920px`, toàn bộ lưới thu gọn về 1 cột tuần tự; dưới `560px`, dải 5 trạm thu gọn thành lưới 2 cột giúp nút hành động chính luôn nằm trọn trong khung nhìn đầu tiên.

## Elevation & Depth

Hệ thống áp dụng triết lý phẳng phân lớp bằng đường kẻ (`1px solid #cad5d0`) và độ chênh sắc độ bề mặt thay vì đổ bóng thẻ. Bóng đổ (`0 3px 10px rgba(0, 0, 0, 0.45)`) chỉ xuất hiện duy nhất trên núm tròn kéo rèm nằm nổi trực tiếp bên trên mặt ảnh để báo hiệu khả năng nắm kéo.

## Shapes

Các tấm bảng chính bo góc `12px` (`--radius-lg`), nút điều khiển và ô mẫu thử bo góc `6px` (`--radius-sm`), còn phần tử phân tách bên trong bảng dùng đường kẻ ngang phẳng không bo góc nhằm triệt tiêu hoàn toàn hiện tượng thẻ lồng trong thẻ.

## Components

### Buttons
- **Shape:** Bo góc `6px` (`--radius-sm`), chiều cao đồng nhất, không dịch chuyển bố cục khi nhấn.
- **Primary:** Nền `#0b3b2e`, chữ `#ffffff`, đổi sang `#125442` khi di chuột.
- **Secondary:** Nền `#ffffff`, viền `1px solid #92a69d`, đổi nền `#e8eeeb` khi di chuột.

### Cards / Containers
- **Corner Style:** `12px` ở cấp bảng ngoài cùng (`.ruled-panel`).
- **Background:** `#ffffff` cho bảng điều khiển, `#141917` cho giếng soi quang học.
- **Shadow Strategy:** Không dùng bóng đổ trên bảng; phân tách bằng đường viền `1px solid #cad5d0`.

### Signature Component: Pipeline Route Strip & Split-Curtain Loupe
- Dải 5 nút trạng thái `S0..S4` hiển thị ô vuông rỗng/đặc chỉ báo bước đang soi, đồng bộ tức thì với rèm kéo đối chiếu pixel trước/sau (hỗ trợ cả kéo chuột cảm ứng và phím mũi tên `ArrowLeft`/`ArrowRight`).

## Do's and Don'ts

### Do:
- **Do** giữ cỡ chữ tối thiểu từ `12px` (`0.75rem`) trở lên trên mọi nhãn thông số và bật `tabular-nums` cho mọi con số đo đạc.
- **Do** đặt các khung ảnh xử lý bên trong giếng tối `#141917` không viền sát chữ để biên ảnh và nhãn chú thích luôn thoáng.

### Don't:
- **Don't** đặt nhãn phụ (eyebrow/kicker) phía trên các thẻ tiêu đề `h1`, `h2`, `h3`.
- **Don't** lồng khung có viền bo góc bên trong một `.ruled-panel`; hãy dùng đường kẻ phân cách ngang (`1px solid` hoặc `1px dashed`).
- **Don't** dùng ký tự emoji thay cho hệ thống biểu tượng vector SVG nét `1.75px`.
