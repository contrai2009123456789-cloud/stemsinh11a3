import os
import cv2
import numpy as np
from flask import Flask, request, render_template, flash, send_from_directory
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = 'nongnghiepthongminh2026'

# Cấu hình upload
app.config['THU_MUC_TAI_LEN'] = 'uploads'
app.config['DINH_DANG_CHO_PHEP'] = {'png', 'jpg', 'jpeg', 'gif'}
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
os.makedirs(app.config['THU_MUC_TAI_LEN'], exist_ok=True)

# ========== TỪ ĐIỂN THÔNG TIN CHẤT ==========
thongtin_chat = {
    'Nitrogen (N)': {
        'trieu_chung': 'Cây bị còi cọc, chóp lá hóa vàng',
        'goi_y_bosung': 'Bổ sung phân đạm (ure, ammonium sulfate)'
    },
    'Phosphorus (P)': {
        'trieu_chung': 'Lá nhỏ, màu lục đậm; thân, rễ kém phát triển',
        'goi_y_bosung': 'Bổ sung phân lân (super lân, lân nung chảy)'
    },
    'Potassium (K)': {
        'trieu_chung': 'Lá màu vàng nhạt, mép lá màu đỏ',
        'goi_y_bosung': 'Bổ sung phân kali (KCl, K2SO4)'
    },
    'Magnesium (Mg)': {
        'trieu_chung': 'Lá màu vàng; mép phiến lá màu cam, đỏ',
        'goi_y_bosung': 'Bổ sung MgSO4 hoặc vôi dolomite'
    },
    'Iron (Fe)': {
        'trieu_chung': 'Gân lá xanh, phiến lá vàng',
        'goi_y_bosung': 'Bổ sung chelate sắt hoặc FeSO4'
    },
    'Manganese (Mn)': {
        'trieu_chung': 'Lá có vết lớn đốm hoại tử dọc theo gân lá',
        'goi_y_bosung': 'Bổ sung MnSO4'
    },
    'Boron (B)': {
        'trieu_chung': 'Vết đốm đen ở lá non và đỉnh sinh trưởng',
        'goi_y_bosung': 'Bổ sung Borax hoặc axit boric'
    },
    'Zinc (Zn)': {
        'trieu_chung': 'Lá có vết hoại tử',
        'goi_y_bosung': 'Bổ sung ZnSO4'
    },
    'Copper (Cu)': {
        'trieu_chung': 'Lá non màu lục đậm',
        'goi_y_bosung': 'Bổ sung CuSO4'
    },
    'Molybdenum (Mo)': {
        'trieu_chung': 'Cây còi cọc, lá màu lục nhạt',
        'goi_y_bosung': 'Bổ sung ammonium molybdate'
    },
    'Sulfur (S)': {
        'trieu_chung': 'Lá hóa vàng, rễ kém phát triển',
        'goi_y_bosung': 'Bổ sung phân chứa lưu huỳnh'
    },
    'Calcium (Ca)': {
        'trieu_chung': 'Lá nhỏ, mềm; chồi đỉnh bị chết',
        'goi_y_bosung': 'Bổ sung vôi hoặc Ca(NO3)2'
    },
    'Chlorine (Cl)': {
        'trieu_chung': 'Lá nhỏ và hóa vàng',
        'goi_y_bosung': 'Bổ sung phân có clo (KCl)'
    }
}

# ========== DỮ LIỆU CHO PHÂN TÍCH THEO TRIỆU CHỨNG ==========
trieuchung_to_chat = {
    'Cây còi cọc, chóp lá vàng': ['Nitrogen (N)'],
    'Lá nhỏ, màu lục đậm': ['Phosphorus (P)'],
    'Thân, rễ kém phát triển': ['Phosphorus (P)', 'Sulfur (S)'],
    'Lá màu vàng nhạt, mép lá đỏ': ['Potassium (K)'],
    'Lá vàng, mép lá cam/đỏ': ['Magnesium (Mg)'],
    'Gân lá xanh, phiến lá vàng': ['Iron (Fe)'],
    'Lá nhỏ và vàng': ['Chlorine (Cl)'],
    'Đốm hoại tử dọc gân lá': ['Manganese (Mn)'],
    'Lá non màu lục đậm': ['Copper (Cu)'],
    'Đốm hoại tử trên lá': ['Zinc (Zn)'],
    'Cây còi cọc, lá lục nhạt': ['Molybdenum (Mo)'],
    'Đốm đen ở lá non, chồi chết': ['Boron (B)'],
    'Lá vàng, rễ kém': ['Sulfur (S)'],
    'Lá nhỏ mềm, chồi đỉnh chết': ['Calcium (Ca)']
}

# ========== HÀM HỖ TRỢ CHO PHÂN TÍCH ẢNH ==========
def kiemtra_dinhdang(ten_file):
    return '.' in ten_file and ten_file.rsplit('.', 1)[1].lower() in app.config['DINH_DANG_CHO_PHEP']

def phan_tich_la(duongdan_anh):
    anh = cv2.imread(duongdan_anh)
    if anh is None:
        return None

    anh_resize = cv2.resize(anh, (500, 500))
    anh_lammin = cv2.GaussianBlur(anh_resize, (5, 5), 0)
    hsv = cv2.cvtColor(anh_lammin, cv2.COLOR_BGR2HSV)

    # Tách lá
    nguong_duoi = np.array([5, 30, 30])
    nguong_tren = np.array([100, 255, 255])
    matna_la = cv2.inRange(hsv, nguong_duoi, nguong_tren)

    kernel = np.ones((5, 5), np.uint8)
    matna_la = cv2.morphologyEx(matna_la, cv2.MORPH_CLOSE, kernel)

    dientich_la = cv2.countNonZero(matna_la)
    if dientich_la < 10000:
        return None

    # Vùng vàng
    matna_vang = cv2.inRange(hsv, (15, 60, 60), (35, 255, 255))
    matna_vang = cv2.bitwise_and(matna_vang, matna_la)
    tile_vang = cv2.countNonZero(matna_vang) / dientich_la

    # Vùng nâu cháy
    matna_nau = cv2.inRange(hsv, (0, 40, 40), (18, 255, 180))
    matna_nau = cv2.bitwise_and(matna_nau, matna_la)
    tile_nau = cv2.countNonZero(matna_nau) / dientich_la

    # Vùng xanh đậm
    matna_xanhdam = cv2.inRange(hsv, (40, 160, 20), (90, 255, 120))
    matna_xanhdam = cv2.bitwise_and(matna_xanhdam, matna_la)
    tile_xanhdam = cv2.countNonZero(matna_xanhdam) / dientich_la

    # Phân tích gân lá
    anh_xam = cv2.cvtColor(anh_resize, cv2.COLOR_BGR2GRAY)
    canh = cv2.Canny(anh_xam, 100, 200)
    canh_tren_la = cv2.bitwise_and(canh, matna_la)
    matdo_ganla = cv2.countNonZero(canh_tren_la) / dientich_la

    du_doan = []

    # Lá khỏe
    if tile_vang < 0.1 and tile_nau < 0.05 and tile_xanhdam < 0.1:
        return ["Lá khỏe mạnh"]

    if tile_nau > 0.1:
        du_doan.append('Potassium (K)')

    if tile_vang > 0.15:
        if matdo_ganla > 0.06:
            du_doan.append('Magnesium (Mg)')
            du_doan.append('Iron (Fe)')
        else:
            du_doan.append('Nitrogen (N)')

    if tile_xanhdam > 0.15:
        du_doan.append('Phosphorus (P)')

    du_doan = list(dict.fromkeys(du_doan))
    return du_doan if du_doan else ["Không xác định rõ - Cần thêm dữ liệu"]

# ========== ROUTE TRANG CHỦ ==========
@app.route('/')
def trang_chu():
    return render_template('modau.html')

# ========== ROUTE CHO PHÂN TÍCH ẢNH ==========
@app.route('/phan-tich-anh', methods=['GET', 'POST'])
def trang_chinh_anh():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('Lỗi: Không tìm thấy tệp tin.')
            return render_template('web.html')

        tep = request.files['file']
        if tep.filename == '':
            flash('Lỗi: Bạn chưa chọn ảnh.')
            return render_template('web.html')

        if tep and kiemtra_dinhdang(tep.filename):
            ten_file = secure_filename(tep.filename)
            duongdan = os.path.join(app.config['THU_MUC_TAI_LEN'], ten_file)
            tep.save(duongdan)

            ketqua_du_doan = phan_tich_la(duongdan)

            if ketqua_du_doan is None:
                flash('Lỗi: Ảnh không rõ nét hoặc không tìm thấy lá.')
                return render_template('web.html')

            ketqua = []
            for chat in ketqua_du_doan:
                if chat in thongtin_chat:
                    ketqua.append({
                        'tenchat': chat,
                        'trieuchung': thongtin_chat[chat]['trieu_chung'],
                        'goi_y_bosung': thongtin_chat[chat]['goi_y_bosung']
                    })
                else:
                    ketqua.append({
                        'tenchat': chat,
                        'trieuchung': 'Bình thường',
                        'goi_y_bosung': 'Tiếp tục chăm sóc'
                    })

            return render_template('web.html', results=ketqua, image_file=ten_file)

        flash('Lỗi: Định dạng ảnh không hỗ trợ.')
        return render_template('web.html')

    # GET request
    return render_template('web.html')

@app.route('/uploads/<tenfile>')
def hien_thi_anh(tenfile):
    return send_from_directory(app.config['THU_MUC_TAI_LEN'], tenfile)

# ========== ROUTE CHO PHÂN TÍCH THEO TRIỆU CHỨNG ==========
@app.route('/trieu-chung', methods=['GET', 'POST'])
def trang_chinh_trieuchung():
    if request.method == 'POST':
        trieuchung_dachon = request.form.getlist('trieuchung')

        if not trieuchung_dachon:
            flash('Vui lòng chọn ít nhất một triệu chứng.')
            return render_template('phantichchu.html', danhsach_trieuchung=trieuchung_to_chat.keys())

        chat_timduoc = set()
        for trieuchung in trieuchung_dachon:
            if trieuchung in trieuchung_to_chat:
                chat_timduoc.update(trieuchung_to_chat[trieuchung])

        danhsach_chat = list(chat_timduoc)
        if len(danhsach_chat) > 5:
            danhsach_chat = danhsach_chat[:5]

        ketqua = []
        for chat in danhsach_chat:
            thongtin = thongtin_chat.get(chat, {})
            ketqua.append({
                'tenchat': chat,
                'trieuchung': thongtin.get('trieu_chung', ''),
                'goi_y_bosung': thongtin.get('goi_y_bosung', '')
            })

        return render_template(
            'phantichchu.html',
            ketqua=ketqua,
            danhsach_trieuchung=trieuchung_to_chat.keys(),
            trieuchung_dachon=trieuchung_dachon
        )

    # GET request
    return render_template('phantichchu.html', danhsach_trieuchung=trieuchung_to_chat.keys())

if __name__ == '__main__':
    app.run(debug=True)  # Tắt debug khi deploy