import ctypes
import cv2
import numpy as np
import math
import pandas as pd
import os
import shutil

DLL_DIR = os.path.dirname(os.path.abspath(__file__))
os.add_dll_directory(DLL_DIR)

# ===============================
# 설정
# ===============================
DLL_PATH = r"./deepimkv.dll"
VIDEO_PATH = "03.mkv"
GPS_LOG_PATH = "20251112.txt"
CSV_GPS_PATH = "test_301000(분당).csv"

GPS_TICK_TOLERANCE = 20
MAP_SIZE = 600
MAP_RADIUS_M = 500
MAP_DIAMETER_M = MAP_RADIUS_M * 2
CENTER_PX = MAP_SIZE // 2
CENTER_PY = MAP_SIZE // 2
GRID_N = 20

# ===============================
# DLL
# ===============================
dll = ctypes.CDLL(DLL_PATH)
dll.OpenVideo.argtypes = [ctypes.c_char_p]
dll.OpenVideo.restype = ctypes.c_bool
dll.ReadNextTick.argtypes = [
    ctypes.POINTER(ctypes.c_longlong),
    ctypes.POINTER(ctypes.c_int)
]
dll.ReadNextTick.restype = ctypes.c_bool
dll.CloseVideo.restype = None

# ===============================
# GPS
# ===============================
def parse_gpgga(line):
    try:
        tick_str, nmea = line.strip().split(",", 1)
        tick = int(tick_str)
        if not nmea.startswith("$GPGGA"):
            return None
        p = nmea.split(",")
        lat = float(p[2][:2]) + float(p[2][2:]) / 60
        lon = float(p[4][:3]) + float(p[4][3:]) / 60
        if p[3] == "S": lat = -lat
        if p[5] == "W": lon = -lon
        return tick, lat, lon
    except:
        return None


def load_gps_log(path):
    gps = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            r = parse_gpgga(l)
            if r:
                gps[r[0]] = (r[1], r[2])
    return gps


def find_nearest_gps(gps, tick, tol):
    if tick in gps:
        return gps[tick]
    c = [(abs(k - tick), gps[k]) for k in gps if abs(k - tick) <= tol]
    return min(c)[1] if c else None

# ===============================
# CSV → link별 meter
# ===============================
def load_links_meter(path, ref_lat, ref_lon):
    df = pd.read_csv(path, encoding="utf-8", engine="python")
    lat_c = "lat_for_kakao" if "lat_for_kakao" in df.columns else "lat"
    lon_c = "lon_for_kakao" if "lon_for_kakao" in df.columns else "lon"

    df["id_or_name"] = df["id_or_name"].astype(str)
    df["link_id"] = df["id_or_name"].str.split("_").str[0]
    df["seq"] = pd.to_numeric(
        df["id_or_name"].str.split("_").str[-1],
        errors="coerce"
    ).fillna(0).astype(int)

    df = df.dropna(subset=[lat_c, lon_c])
    df = df.sort_values(["link_id", "seq"])

    cos_lat = math.cos(math.radians(ref_lat))
    links = {}

    for _, r in df.iterrows():
        dx = (r[lon_c] - ref_lon) * 111000 * cos_lat
        dy = (r[lat_c] - ref_lat) * 111000
        links.setdefault(r["link_id"], []).append((dx, dy))

    return links

# ===============================
# Grid 생성 (link 유지)
# ===============================
def build_grid_links(links, n):
    centers = []
    for pts in links.values():
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        centers.append((sum(xs)/len(xs), sum(ys)/len(ys)))

    xs = [c[0] for c in centers]
    ys = [c[1] for c in centers]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    gx = (max_x - min_x) / n
    gy = (max_y - min_y) / n

    grid = {}

    for link_id, pts in links.items():
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)

        ix = min(int((cx - min_x) / gx), n-1)
        iy = min(int((cy - min_y) / gy), n-1)

        grid.setdefault((ix, iy), {})[link_id] = pts

    return [
        {
            "center": (
                sum(p[0] for pts in cell.values() for p in pts) /
                sum(len(pts) for pts in cell.values()),
                sum(p[1] for pts in cell.values() for p in pts) /
                sum(len(pts) for pts in cell.values())
            ),
            "links": cell
        }
        for cell in grid.values()
    ]

# ===============================
# Utils
# ===============================
def in_radius(dx, dy):
    return dx*dx + dy*dy <= MAP_RADIUS_M*MAP_RADIUS_M


def to_pixel(dx, dy):
    return (
        CENTER_PX + int(dx / MAP_DIAMETER_M * MAP_SIZE),
        CENTER_PY - int(dy / MAP_DIAMETER_M * MAP_SIZE)
    )

def calc_heading(lat1, lon1, lat2, lon2):
    d_lon = math.radians(lon2 - lon1)
    lat1_r, lat2_r = math.radians(lat1), math.radians(lat2)
    x = math.sin(d_lon) * math.cos(lat2_r)
    y = math.cos(lat1_r) * math.sin(lat2_r) - math.sin(lat1_r) * math.cos(lat2_r) * math.cos(d_lon)
    heading = math.degrees(math.atan2(x, y))
    return (heading + 360) % 360

def draw_fov_zone(img, cx, cy, heading, fov_dist_px, fov_angle_left, fov_angle_right):
    """
    FOV 영역을 반투명하게 표시 (is_in_fov와 동일한 좌표계 사용)
    
    좌표계:
    - heading=0 = 북쪽 (화면 위쪽)
    - heading=90 = 동쪽 (화면 오른쪽)
    - 화면에서 Y축이 뒤집혀있음 (위가 +y)
    """
    # 부채꼴 꼭지점 계산 (is_in_fov와 동일한 로직)
    points = [(cx, cy)]  # 중심점
    
    # 좌측 끝에서 우측 끝까지 호를 따라 점 생성
    num_arc_points = 30
    for i in range(num_arc_points + 1):
        # -fov_angle_left ~ +fov_angle_right 범위
        relative_angle = -fov_angle_left + (fov_angle_left + fov_angle_right) * i / num_arc_points
        
        # heading 기준 절대 각도 (북쪽=0, 시계방향 증가)
        absolute_angle = heading + relative_angle
        
        # 화면 좌표로 변환
        # 북쪽(0도)이 화면 위쪽(-y 방향), 동쪽(90도)이 화면 오른쪽(+x 방향)
        angle_rad = math.radians(absolute_angle)
        px = cx + fov_dist_px * math.sin(angle_rad)
        py = cy - fov_dist_px * math.cos(angle_rad)  # Y축 뒤집힘
        points.append((int(px), int(py)))
    
    points_array = np.array(points, np.int32)
    
    # 반투명 채우기
    overlay = img.copy()
    cv2.fillPoly(overlay, [points_array], (0, 255, 255))
    cv2.addWeighted(overlay, 0.2, img, 0.8, 0, img)
    
    # 테두리
    cv2.polylines(img, [points_array], True, (0, 200, 200), 2)
    
    return img

def is_in_fov(dx, dy, heading, fov_dist, fov_angle_left, fov_angle_right):
    """
    현재 위치 기준 상대 좌표(dx, dy)가 FOV 내에 있는지 확인
    dx: 동쪽(오른쪽) 방향 거리 (m)
    dy: 북쪽(위쪽) 방향 거리 (m)
    heading: 현재 주행 방향 (0=북, 90=동, 180=남, 270=서)
    
    화면 좌표계:
    - 위쪽이 북쪽 (+dy)
    - 오른쪽이 동쪽 (+dx)
    """
    dist = math.sqrt(dx*dx + dy*dy)
    if dist > fov_dist:
        return False
    
    # 점의 방위각 계산 (북쪽=0도, 시계방향 증가)
    # atan2(dx, dy)는 북쪽 기준, 동쪽이 +90도
    point_angle = math.degrees(math.atan2(dx, dy))
    point_angle = (point_angle + 360) % 360
    
    # heading 기준 상대 각도 계산
    # 양수: 오른쪽(시계방향), 음수: 왼쪽(반시계방향)
    relative_angle = point_angle - heading
    
    # -180 ~ 180 범위로 정규화
    if relative_angle > 180:
        relative_angle -= 360
    elif relative_angle < -180:
        relative_angle += 360
    
    # FOV 범위 체크
    # relative_angle > 0: 오른쪽 (fov_angle_right 적용)
    # relative_angle < 0: 왼쪽 (fov_angle_left 적용)
    if relative_angle >= 0:
        return relative_angle <= fov_angle_right
    else:
        return abs(relative_angle) <= fov_angle_left

# ===============================
# FOV 설정
# ===============================
FOV_DISTANCE = 120
FOV_ANGLE_LEFT = 40
FOV_ANGLE_RIGHT = 80
FOV_MARGIN = 2  # FOV 경계 판정 마진 (도)

prev_lat, prev_lon = None, None
current_heading = 0

fov_dist_px = int(FOV_DISTANCE / MAP_DIAMETER_M * MAP_SIZE)

# ===============================
# 표시 옵션 (True/False)
# ===============================
SHOW_PIPE_POINTS = True
SHOW_PIPE_LINES = True

# ===============================
# 이미지 저장 옵션
# ===============================
SAVE_IMAGES = True
SAVE_IMAGE_PATH = "./output_images/"
SAVE_FRAME_INTERVAL = 150

# 비디오 저장 옵션
SAVE_VIDEO = True
SAVE_VIDEO_PATH = "./output_video.mp4"
video_writer = None

# FOV 선 색상 모드
# 1: 점 1개만 FOV 내부여도 해당 link_id 전체 색상 적용
# 2: 양 끝점 모두 FOV 내부일 때만 색상 적용 (기본값)
FOV_LINE_MODE = 1

# ===============================
# 색상 정의 (BGR)
# ===============================
COLOR_CURRENT_FOV = (0, 0, 255)      # 빨간색: 현재 FOV 내 파이프
COLOR_RECOGNIZED = (0, 165, 255)     # 주황색: 이전에 인식된 파이프
COLOR_NOT_RECOGNIZED = (255, 0, 0)   # 파랑색: 아직 인식 안 된 파이프
COLOR_VEHICLE = (0, 0, 0)            # 검은색: 차량 위치

# 좌/중앙/우 분류 색상 (BGR)
COLOR_FOV_LEFT = (0, 255, 0)         # 초록색: FOV 내 좌측
COLOR_FOV_CENTER = (0, 0, 255)       # 빨간색: FOV 내 중앙
COLOR_FOV_RIGHT = (128, 128, 128)    # 회색: FOV 내 우측

# 좌/중앙/우 경계 각도 (균등 분할: 각 40도씩)
ANGLE_LEFT_BOUNDARY = -40 / 3        # -13.3도
ANGLE_RIGHT_BOUNDARY = 80 / 3        # 26.7도

# ===============================
# Main
# ===============================
gps_data = load_gps_log(GPS_LOG_PATH)
first_tick = sorted(gps_data)[0]
ref_lat, ref_lon = gps_data[first_tick]

links = load_links_meter(CSV_GPS_PATH, ref_lat, ref_lon)
grid_cells = build_grid_links(links, GRID_N)

dll.OpenVideo(VIDEO_PATH.encode())
cap = cv2.VideoCapture(VIDEO_PATH)

tick_pts = ctypes.c_longlong()
tick_meta = ctypes.c_int()
virtual_map = np.ones((MAP_SIZE, MAP_SIZE, 3), np.uint8) * 255

last_valid_gps = None

# 인식된 파이프 점 저장 (link_id, point_index)
recognized_points = set()

# 이미지 저장 폴더 생성
# 이미지 폴더: 있으면 삭제 후 재생성
if SAVE_IMAGES:
    if os.path.exists(SAVE_IMAGE_PATH):
        shutil.rmtree(SAVE_IMAGE_PATH)
    os.makedirs(SAVE_IMAGE_PATH)

# 프레임 카운터
frame_count = 0
saved_image_count = 0

try:
  while True:
    ret, frame = cap.read()
    if not ret:
        break

    if not dll.ReadNextTick(ctypes.byref(tick_pts), ctypes.byref(tick_meta)):
        break

    frame_count += 1

    gps = find_nearest_gps(gps_data, tick_meta.value, GPS_TICK_TOLERANCE)
    
    if gps:
        last_valid_gps = gps
    
    virtual_map[:] = 255

    if last_valid_gps:
        lat, lon = last_valid_gps

        if prev_lat is not None and prev_lon is not None:
            dlat = (lat - prev_lat) * 111000
            dlon = (lon - prev_lon) * 111000 * math.cos(math.radians(lat))
            dist = math.sqrt(dlat**2 + dlon**2)
            
            if dist > 0.5:
                current_heading = calc_heading(prev_lat, prev_lon, lat, lon)
        
        prev_lat = lat
        prev_lon = lon

        cos_lat = math.cos(math.radians(ref_lat))
        cx = (lon - ref_lon) * 111000 * cos_lat
        cy = (lat - ref_lat) * 111000

        # FOV 영역 그리기
        draw_fov_zone(virtual_map, CENTER_PX, CENTER_PY, current_heading, fov_dist_px, FOV_ANGLE_LEFT, FOV_ANGLE_RIGHT)

        # ===============================
        # 1st Pass: FOV 체크 및 recognized_points 업데이트
        # ===============================
        current_fov_points = set()
        
        # 좌/중앙/우 link_id 저장
        fov_left_links = set()
        fov_center_links = set()
        fov_right_links = set()
        
        # link_id별 FOV 내 점 좌표 저장 (방향 계산용)
        fov_link_points = {}  # {link_id: [(dx, dy, point_idx), ...]}
        
        for cell in grid_cells:
            cell_dx = cell["center"][0] - cx
            cell_dy = cell["center"][1] - cy
            if not in_radius(cell_dx, cell_dy):
                continue

            for link_id, link_pts in cell["links"].items():
                for point_idx, (x, y) in enumerate(link_pts):
                    dx = x - cx
                    dy = y - cy
                    if not in_radius(dx, dy):
                        continue

                    current_in_fov = is_in_fov(dx, dy, current_heading, FOV_DISTANCE, FOV_ANGLE_LEFT, FOV_ANGLE_RIGHT)
                    
                    point_key = (link_id, point_idx)
                    
                    if current_in_fov:
                        # 상대 각도 계산
                        point_angle = math.degrees(math.atan2(dx, dy))
                        point_angle = (point_angle + 360) % 360
                        relative_angle = point_angle - current_heading
                        if relative_angle > 180:
                            relative_angle -= 360
                        elif relative_angle < -180:
                            relative_angle += 360
                        
                        # 좌/중앙/우 분류
                        if relative_angle < ANGLE_LEFT_BOUNDARY:
                            position = "left"
                            fov_left_links.add(link_id)
                        elif relative_angle > ANGLE_RIGHT_BOUNDARY:
                            position = "right"
                            fov_right_links.add(link_id)
                        else:
                            position = "center"
                            fov_center_links.add(link_id)
                        
                        current_fov_points.add((point_key, position, (dx, dy)))
                        recognized_points.add(point_key)
                        
                        # link_id별 점 좌표 저장
                        if link_id not in fov_link_points:
                            fov_link_points[link_id] = []
                        fov_link_points[link_id].append((dx, dy, point_idx))

        # 각 link_id의 가로/세로 방향 계산
        fov_vertical_links = set()   # 세로 (heading과 평행)
        fov_horizontal_links = set() # 가로 (heading과 수직)
        
        for link_id, points in fov_link_points.items():
            if len(points) < 2:
                continue  # 점이 2개 미만이면 방향 판단 불가
            
            # point_idx 기준 정렬
            sorted_pts = sorted(points, key=lambda p: p[2])
            
            # 시작점과 끝점
            start_dx, start_dy, _ = sorted_pts[0]
            end_dx, end_dy, _ = sorted_pts[-1]
            
            delta_x = end_dx - start_dx
            delta_y = end_dy - start_dy
            
            # link 연결 각도 (북쪽=0도 기준)
            if delta_x == 0 and delta_y == 0:
                continue
            link_angle = math.degrees(math.atan2(delta_x, delta_y))
            link_angle = (link_angle + 360) % 360
            
            # heading 기준 상대 각도
            relative_to_heading = link_angle - current_heading
            if relative_to_heading > 180:
                relative_to_heading -= 360
            elif relative_to_heading < -180:
                relative_to_heading += 360
            
            relative_to_heading = abs(relative_to_heading)
            
            # 45도 기준으로 가로/세로 판단
            if relative_to_heading < 45 or relative_to_heading > 135:
                fov_vertical_links.add(link_id)    # 세로: heading과 평행
            else:
                fov_horizontal_links.add(link_id)  # 가로: heading과 수직
        
        # 디버그: 현재 프레임의 FOV 내 점 개수 출력
        if frame_count % 30 == 0:
            left_count = sum(1 for fp in current_fov_points if fp[1] == "left")
            center_count = sum(1 for fp in current_fov_points if fp[1] == "center")
            right_count = sum(1 for fp in current_fov_points if fp[1] == "right")
            print(f"Frame {frame_count}: 좌{left_count} 중{center_count} 우{right_count} | 세로{len(fov_vertical_links)} 가로{len(fov_horizontal_links)} | heading={current_heading:.1f}")
        
        # frame_000008 (1200) 상세 디버그
        if frame_count == 1200:
            print("\n=== Frame 1200 상세 디버그 ===")
            print(f"current_fov_points 개수: {len(current_fov_points)}")
            print(f"fov_left_links: {fov_left_links}")
            print(f"fov_center_links: {fov_center_links}")
            print(f"fov_right_links: {fov_right_links}")
            for fp in list(current_fov_points)[:10]:
                print(f"  FOV점: {fp}")
            print("=== 디버그 끝 ===\n")

        # ===============================
        # 2nd Pass: 그리기
        # ===============================
        for cell in grid_cells:
            cell_dx = cell["center"][0] - cx
            cell_dy = cell["center"][1] - cy
            if not in_radius(cell_dx, cell_dy):
                continue

            for link_id, link_pts in cell["links"].items():
                prev = None
                for point_idx, (x, y) in enumerate(link_pts):
                    dx = x - cx
                    dy = y - cy
                    if not in_radius(dx, dy):
                        prev = None
                        continue

                    point_key = (link_id, point_idx)
                    
                    p = to_pixel(dx, dy)
                    
                    # 선 그리기
                    if prev:
                        if SHOW_PIPE_LINES:
                            prev_point_key = (link_id, point_idx - 1)
                            curr_in_fov = any(fp[0] == point_key for fp in current_fov_points)
                            prev_in_fov = any(fp[0] == prev_point_key for fp in current_fov_points)
                            
                            # 현재 점의 위치 (left/center/right) 찾기
                            curr_position = None
                            for fp in current_fov_points:
                                if fp[0] == point_key:
                                    curr_position = fp[1]
                                    break
                            
                            if FOV_LINE_MODE == 1:
                                # 모드 1: 양 끝점 중 최소 1개가 FOV 내부일 때 색상 적용
                                if curr_in_fov or prev_in_fov:
                                    if curr_position == "center":
                                        line_color = COLOR_FOV_CENTER
                                    elif curr_position == "left":
                                        line_color = COLOR_FOV_LEFT
                                    elif curr_position == "right":
                                        line_color = COLOR_FOV_RIGHT
                                    else:
                                        # curr가 FOV 외부면 prev의 위치 확인
                                        for fp in current_fov_points:
                                            if fp[0] == prev_point_key:
                                                if fp[1] == "center":
                                                    line_color = COLOR_FOV_CENTER
                                                elif fp[1] == "left":
                                                    line_color = COLOR_FOV_LEFT
                                                elif fp[1] == "right":
                                                    line_color = COLOR_FOV_RIGHT
                                                break
                                        else:
                                            line_color = COLOR_NOT_RECOGNIZED
                                else:
                                    line_color = COLOR_NOT_RECOGNIZED
                            else:
                                # 모드 2: 양 끝점 모두 FOV 내부일 때만 색상 적용
                                if curr_in_fov and prev_in_fov:
                                    if curr_position == "center":
                                        line_color = COLOR_FOV_CENTER
                                    elif curr_position == "left":
                                        line_color = COLOR_FOV_LEFT
                                    elif curr_position == "right":
                                        line_color = COLOR_FOV_RIGHT
                                    else:
                                        line_color = COLOR_NOT_RECOGNIZED
                                else:
                                    line_color = COLOR_NOT_RECOGNIZED
                            
                            cv2.line(virtual_map, prev, p, line_color, 1)
                    
                    # 점 색상 결정 및 그리기
                    if SHOW_PIPE_POINTS:
                        # current_fov_points에서 해당 점 찾기
                        fov_point = None
                        for fp in current_fov_points:
                            if fp[0] == point_key:
                                fov_point = fp
                                break
                        
                        if fov_point:
                            position = fov_point[1]
                            if position == "left":
                                point_color = COLOR_FOV_LEFT      # 초록색: 좌측
                            elif position == "right":
                                point_color = COLOR_FOV_RIGHT     # 회색: 우측
                            else:
                                point_color = COLOR_FOV_CENTER    # 빨간색: 중앙
                        elif point_key in recognized_points:
                            point_color = COLOR_RECOGNIZED        # 주황색: 이전에 인식됨
                        else:
                            point_color = COLOR_NOT_RECOGNIZED    # 초록색: 아직 인식 안 됨
                        cv2.circle(virtual_map, p, 3, point_color, -1)
                    
                    prev = p
                    
        # 차량 위치 그리기
        cv2.circle(virtual_map, (CENTER_PX, CENTER_PY), 6, COLOR_VEHICLE, -1)

    # 출력 이미지 생성
    out = np.hstack([
        frame,
        cv2.resize(virtual_map, (virtual_map.shape[1], frame.shape[0]))
    ])
    
    # 이미지 저장
    if SAVE_IMAGES and frame_count % SAVE_FRAME_INTERVAL == 0:
        save_filename = os.path.join(SAVE_IMAGE_PATH, f"frame_{saved_image_count:06d}.jpg")
        cv2.imwrite(save_filename, out)
        saved_image_count += 1
    
    # 비디오 저장
    if SAVE_VIDEO:
        if video_writer is None:
            h, w = out.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(SAVE_VIDEO_PATH, fourcc, 30, (w, h))
        video_writer.write(out)
    
    cv2.imshow("Navigation Mode (Grid + Link Preserved)", out)
    if cv2.waitKey(1) & 0xFF == 27:
        break

except KeyboardInterrupt:
    print("\n사용자에 의해 종료됨 (Ctrl+C)")

finally:
    # 비디오 저장 완료
    if SAVE_VIDEO and video_writer is not None:
        video_writer.release()
        print(f"비디오 저장 완료: {SAVE_VIDEO_PATH}")
    
    cap.release()
    dll.CloseVideo()
    cv2.destroyAllWindows()
    
    print(f"총 {frame_count} 프레임 처리 완료")
    print(f"저장된 이미지: {saved_image_count}장")




