# Kế hoạch Clone Web Dashboard — EcoSort UI

> Nguồn tham chiếu: `App_AI_powered_waste_sorting-main/App_AI_powered_waste_sorting-main/`
> (web Next.js + QSS desktop + ảnh chụp màn hình trong `docs/assets/screenshots/`)
> Đích: `frontend/dashboard/` — SPA thuần HTML + CSS + JavaScript (ES Modules), không cần bước build.

---

## 1. Nguồn đã phân tích

| Nguồn | Vai trò |
|---|---|
| `web/src/app/globals.css` | Hệ token thật của bản web (biến `--stitch-*`, `--user-*`) |
| `web/src/components/user-dashboard-panel.tsx` | Cấu trúc sidebar, nhóm điều hướng user |
| `web/src/components/user-dashboard/stitch-user-overview.tsx` | Bố cục Tổng quan (KPI, bar chart, advice, bin status) |
| `web/src/components/chat/chat-panel.tsx` | Khung chat EcoPet, bubble, quick prompts |
| `web/src/components/admin-accounts-panel.tsx` | Bảng tài khoản + form tạo mới |
| `app/agent/user_dashboard.py`, `user_experience_cards.py`, `user_screen_experience.py` | Mô hình dữ liệu: 3 nhóm rác, Eco Score, cảnh báo thùng đầy, gợi ý |
| `app/ui/resources/qss/light.qss` | Palette sáng desktop (Tailwind slate + emerald) |
| `app/ui/resources/qss/dark.qss` | Palette tối (navy `#0B1326`, mint `#4EDEA3`) |
| `docs/assets/screenshots/web-*.png` | Bố cục trực quan 6 màn hình |
| `app/ui/resources/icons/*.svg` | Bộ icon gốc (đã copy) |

---

## 2. Cấu trúc thư mục

```text
frontend/dashboard/
├── index.html                 # App shell + mount point, nạp module ES
├── css/
│   ├── tokens.css             # Design tokens sáng/tối (bảng bên dưới)
│   └── app.css                # Layout, component, page, responsive
├── js/
│   ├── data.js                # Mock data sát thực tế (KPI, thùng, trạm, cảnh báo, tài khoản)
│   ├── icons.js               # Icon registry (SVG inline, currentColor)
│   ├── charts.js              # Bar / line / donut / stacked-bar bằng SVG thuần
│   └── app.js                 # Router hash, theme, render trang, toast, tương tác
├── assets/
│   └── icons/                 # 17 SVG + logo-512.png copy từ dự án mẫu
│       ├── logo.svg, recycle.svg, history.svg, mapping.svg, settings.svg,
│       ├── web.svg, hardware.svg, log.svg, camera.svg, snapshot.svg,
│       ├── capture.svg, pause.svg, play.svg, stop.svg, eye.svg, eye-off.svg,
│       ├── speaker.svg, logo-512.png
└── README.md                  # Cách chạy & phạm vi mock data
```

**Định tuyến (hash, không reload):**

| Hash | Trang |
|---|---|
| `#/overview` | Tổng quan (User Dashboard) |
| `#/map` | Bản đồ trạm / thùng (Bin Map) |
| `#/analytics` | Thống kê & Cảnh báo (Analytics & Alerts) |
| `#/ecopet` | Trợ lý AI Chat (EcoPet) |
| `#/admin` | Quản trị (Accounts & Roles) |

---

## 3. Design Tokens

### 3.1 Light mode (mặc định — theo `stitch` + ảnh chụp)

| Token | Giá trị | Dùng cho |
|---|---|---|
| `--bg` | `#F5F7F2` | Nền workspace (gradient nhẹ `#FBFCF9 → #F5F7F2`) |
| `--sidebar-bg` | `#F7F9F5` | Sidebar |
| `--panel` | `#FFFFFF` | Card, bảng, topbar |
| `--panel-muted` | `#F3F3F3` | Header bảng, hover nhẹ |
| `--border` | `#D7E0D2` | Viền card (1px), chia cột |
| `--text` | `#17211B` | Chữ chính |
| `--heading` | `#000101` | H1/H2, số KPI |
| `--muted` | `#536158` | Nhãn, chú thích |
| `--primary` | `#256C3A` | Nút chính, link, active nav |
| `--primary-hover` | `#1E5D31` | Hover nút chính |
| `--primary-soft` | `#E3F4DC` | Nav active, badge nhạt, progress |
| `--lime` | `#BCF0AE` | Điểm nhấn (badge, avatar) |
| `--advice-bg` | `#EDF8E9` | Card "Lời khuyên cho bạn" |
| `--advice-border` | `#BDDDB3` | Viền card lời khuyên |
| `--success` | `#2D5A27` | Chip Hữu cơ, trạng thái ổn |
| `--danger` | `#BA1A1A` | Chip Vô cơ, cảnh báo nguy hiểm |
| `--danger-soft` | `#FEF2F2` | Nền cảnh báo |
| `--warning` | `#B45309` | Cảnh báo mức trung bình |
| `--warning-soft` | `#FFFBEB` | Nền cảnh báo vàng |
| `--info` | `#2563EB` | Chip Tái chế, thông tin |
| `--chart-gray` | `#C5C6CA` | Cột biểu đồ không active |
| `--shadow` | `0 10px 26px rgba(37,60,45,.055)` | Bóng card |

### 3.2 Dark mode (theo `dark.qss`)

| Token | Giá trị | Dùng cho |
|---|---|---|
| `--bg` | `#0B1326` | Nền |
| `--sidebar-bg` | `rgba(11,19,38,.92)` | Sidebar |
| `--panel` | `rgba(45,52,73,.58)` | Card (kết hợp nền thành `#1A2236`) |
| `--panel-muted` | `rgba(6,14,32,.55)` | Vùng lõm, header bảng |
| `--border` | `rgba(255,255,255,.06)` | Viền card |
| `--border-accent` | `rgba(78,222,163,.14)` | Viền sidebar/nhấn |
| `--text` | `#DAE2FD` | Chữ chính |
| `--heading` | `#FFFFFF` | Tiêu đề |
| `--muted` | `#BBCABF` | Nhãn phụ |
| `--primary` | `#4EDEA3` | Nút chính / nav active |
| `--primary-hover` | `#6FFBBE` | Hover |
| `--primary-ink` | `#002113` | Chữ trên nút chính |
| `--primary-soft` | `rgba(16,185,129,.18)` | Nav active |
| `--cyan` | `#4CD7F6` | Focus ring, mono, dữ liệu |
| `--danger` | `#F43F5E` | Nguy hiểm |
| `--danger-text` | `#FFDAD6` | Chữ cảnh báo |
| `--warning` | `#F59E0B` | Cảnh báo |
| `--info` | `#3B82F6` | Thông tin |
| `--shadow` | `0 10px 30px rgba(0,0,0,.35)` | Bóng card |

### 3.3 Hình khối, chữ, chuyển động (dùng chung)

| Token | Giá trị |
|---|---|
| `--radius-sm` | `4px` (card theo phong cách stitch; dark dùng `8–12px` qua override) |
| `--radius-md` | `8px` (input, button, chip) |
| `--radius-lg` | `12px` (modal/toast dark) |
| `--pill` | `999px` |
| `--font-sans` | `"Be Vietnam Pro", "Segoe UI", system-ui, sans-serif` |
| `--font-mono` | `"JetBrains Mono", "Cascadia Mono", Consolas, monospace` |
| `--text-xs … --text-3xl` | `11/12/13/14/16/18/22/28/34px` |
| `--ease` | `cubic-bezier(.4,0,.2,1)`, thời lượng `150–300ms` |
| `--sidebar-w` | `280px` (collapsed `80px`) |
| `--topbar-h` | `58px` |
| Hover | Light: panel `#F0F7EC` + viền `#B9D7B0`; nav active nền `#E3F4DC`, chữ `#1F6535`, vạch trái 4px `#2F9B52`. Dark: surface sáng hơn 6%, viền `rgba(78,222,163,.62)`, nav active nền `rgba(16,185,129,.18)` + vạch `#4EDEA3`. |

### 3.4 Badge & trạng thái

| Badge | Light | Dark |
|---|---|---|
| success | nền `#E7F4EE`, chữ `#047857`, viền `#B7E3C7` | nền `rgba(16,185,129,.16)`, chữ `#6FFBBE` |
| warning | nền `#FEF3C7`, chữ `#92400E` | nền `rgba(245,158,11,.16)`, chữ `#FCD34D` |
| danger | nền `#FEE2E2`, chữ `#B91C1C` | nền `rgba(244,63,94,.16)`, chữ `#FFDAD6` |
| info | nền `#DBEAFE`, chữ `#1D4ED8` | nền `rgba(59,130,246,.18)`, chữ `#93C5FD` |
| neutral | nền `#F1F5F9`, chữ `#475569` | nền `rgba(148,163,184,.14)`, chữ `#CBD5E1` |

---

## 4. Danh sách component

### 4.1 App Shell (Bước 2)

| Component | Mô tả |
|---|---|
| `Sidebar` | Brand (logo + tên + subtitle), 5 mục điều hướng chính, divider, nhóm phụ (Lịch sử, Thiết bị, Báo cáo), card trạng thái "Thiết bị EcoSort", nút thu gọn |
| `Topbar` | Tiêu đề trang, ô tìm kiếm, nút chuông + badge, nút đổi Dark/Light, account chip, nút đăng xuất |
| `MobileNav` | Bottom taskbar 4 mục + drawer cho màn hình < 900px |
| `KpiCard` | Icon tile, nhãn, số lớn + đơn vị, chú thích, delta |
| `Panel` | Card trắng, header eyebrow/title + action icon |
| `StatusBadge` | 5 biến thể màu, dot pulse cho "online" |
| `Toast` | Stack góc phải dưới, 4 loại (success/error/warning/info), tự ẩn 3.6s, có nút đóng |
| `Meter` | Thanh tiến trình mức đầy thùng |
| `DataTable` | Header uppercase, hàng hover, responsive scroll |
| `SegmentedRange` | Chọn 7/30/90/180 ngày |
| `EmptyState` | Trạng thái không có dữ liệu |

### 4.2 Trang chức năng (Bước 3)

**Tổng quan** — 4 KPI (Tổng lượt phân loại, Tỷ lệ tái chế, Độ tin cậy AI, Eco Score), banner cảnh báo thùng đầy, biểu đồ cột 7 ngày, card lời khuyên, trạng thái 9 thùng (3 trạm × 3 ngăn), bảng 6 lượt phân loại gần đây.

**Bản đồ trạm** — thanh chip tổng quan (số trạm, marker, đồng bộ), khung bản đồ SVG tương tác (zoom +/−, kéo pan, 3 marker trạm, click chọn), danh sách 3 trạm kèm badge cảnh báo, panel chi tiết bên phải với 3 ngăn hữu cơ/vô cơ/tái chế + mức đầy + trạng thái.

**Thống kê & Cảnh báo** — dải 5 KPI phụ, biểu đồ đường xu hướng 30 ngày, donut tỷ lệ 3 nhóm, cột chồng theo ngày, panel "Hôm qua bạn đã bỏ gì", bảng nhật ký cảnh báo (mức độ, thiết bị, thời gian, trạng thái, hành động xử lý) + bộ lọc.

**EcoPet Chat** — card giới thiệu + 3 số liệu (Eco Score, Tái chế, Hôm nay), 4 thẻ gợi ý câu hỏi nhanh, khung hội thoại có bubble user/assistant, typing indicator, ô nhập + nút gửi, gợi ý xanh.

**Quản trị** — panel "Quản lý tài khoản" (avatar, username, role, trạng thái, nút Vô hiệu/Đặt lại), form "Thêm tài khoản" bên phải, bảng ma trận phân quyền Admin/User, panel roles & permissions.

---

## 5. Icon đã copy

Đã sao chép 17 SVG + `logo-512.png` vào `frontend/dashboard/assets/icons/`:
`logo.svg`, `recycle.svg`, `history.svg`, `mapping.svg`, `settings.svg`, `web.svg`, `hardware.svg`, `log.svg`, `camera.svg`, `snapshot.svg`, `capture.svg`, `pause.svg`, `play.svg`, `stop.svg`, `eye.svg`, `eye-off.svg`, `speaker.svg`.

Ngoài ra `js/icons.js` chứa bộ icon inline (stroke `currentColor`) cho nav/topbar/trạng thái để đổi màu theo theme.

---

## 6. Ghi chú triển khai

- **Không thêm dependency**: biểu đồ vẽ bằng SVG, bản đồ là SVG stylized (pan/zoom bằng JS) → chạy offline, không phụ thuộc tile OSM.
- **Theme**: lưu `localStorage["ecosort-theme"]`, tôn trọng `prefers-color-scheme` lần đầu.
- **Dữ liệu**: mock cố định trong `data.js`, mô phỏng 38 lượt / 30 ngày, 9 thùng, 6 cảnh báo, 5 tài khoản, 2 role.
- **Tương tác**: đổi range ngày cập nhật chart; click marker cập nhật panel; chat trả lời theo kịch bản; admin bật/tắt tài khoản, tạo mới (validate), đổi role; toast xác nhận.
- **Tích hợp**: Flask đã phục vụ toàn bộ `frontend/`, nên mở `http://127.0.0.1:5050/dashboard/` sau khi chạy backend. Có thể thêm link từ app hiện tại nếu muốn.
