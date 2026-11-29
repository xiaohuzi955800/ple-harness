import sys
import math
import ifcopenshell
import ifcopenshell.guid
import ifcopenshell.validate

OUT_PATH = sys.argv[1] if len(sys.argv) > 1 else "output/model.ifc"

model = ifcopenshell.file(schema='IFC4')

project = model.create_entity('IfcProject', GlobalId=ifcopenshell.guid.new(), Name='DataHallProject')
length_unit = model.create_entity('IfcSIUnit', UnitType='LENGTHUNIT', Prefix='MILLI', Name='METRE')
plane_angle_unit = model.create_entity('IfcSIUnit', UnitType='PLANEANGLEUNIT', Name='RADIAN')
unit_assignment = model.create_entity('IfcUnitAssignment', Units=[length_unit, plane_angle_unit])
project.UnitsInContext = unit_assignment

subcontexts = model.by_type('IfcGeometricRepresentationSubContext')
if subcontexts:
    context = subcontexts[0]
else:
    context_3d = model.create_entity('IfcGeometricRepresentationContext', ContextIdentifier='Model', ContextType='Model', CoordinateSpaceDimension=3, Precision=0.01, WorldCoordinateSystem=model.create_entity('IfcAxis2Placement3D', Location=model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0, 0.0])))
    context = model.create_entity('IfcGeometricRepresentationSubContext', ContextIdentifier='Body', ContextType='Model', ParentContext=context_3d, TargetView='MODEL_VIEW')

site = model.create_entity('IfcSite', GlobalId=ifcopenshell.guid.new(), Name='Site')
building = model.create_entity('IfcBuilding', GlobalId=ifcopenshell.guid.new(), Name='DataHallBuilding')
storey = model.create_entity('IfcBuildingStorey', GlobalId=ifcopenshell.guid.new(), Name='Ground Floor', Elevation=0.0)

model.create_entity('IfcRelAggregates', GlobalId=ifcopenshell.guid.new(), RelatingObject=project, RelatedObjects=[site])
model.create_entity('IfcRelAggregates', GlobalId=ifcopenshell.guid.new(), RelatingObject=site, RelatedObjects=[building])
model.create_entity('IfcRelAggregates', GlobalId=ifcopenshell.guid.new(), RelatingObject=building, RelatedObjects=[storey])

storey_placement = model.create_entity('IfcLocalPlacement', RelativePlacement=model.create_entity('IfcAxis2Placement3D', Location=model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0, 0.0])))
site.ObjectPlacement = model.create_entity('IfcLocalPlacement', RelativePlacement=model.create_entity('IfcAxis2Placement3D', Location=model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0, 0.0])))
building.ObjectPlacement = model.create_entity('IfcLocalPlacement', PlacementRelTo=site.ObjectPlacement, RelativePlacement=model.create_entity('IfcAxis2Placement3D', Location=model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0, 0.0])))
storey.ObjectPlacement = storey_placement

def create_box(w, d, h, cx, cy, z, name="Box", obj_type="Box", is_segment=False, svc=None, cls="proxy"):
    profile = model.create_entity('IfcRectangleProfileDef', ProfileType='AREA', XDim=float(w), YDim=float(d))
    direction = model.create_entity('IfcDirection', DirectionRatios=[0.0, 0.0, 1.0])
    solid = model.create_entity('IfcExtrudedAreaSolid', SweptArea=profile, ExtrudedDirection=direction, Position=model.create_entity('IfcAxis2Placement3D', Location=model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0, 0.0])), Depth=float(h))
    item = model.create_entity('IfcShapeRepresentation', ContextOfItems=context, RepresentationIdentifier='Body', RepresentationType='SweptSolid', Items=[solid])
    shape = model.create_entity('IfcProductDefinitionShape', Representations=[item])
    placement = model.create_entity('IfcLocalPlacement', PlacementRelTo=storey_placement, RelativePlacement=model.create_entity('IfcAxis2Placement3D', Location=model.create_entity('IfcCartesianPoint', Coordinates=[float(cx), float(cy), float(z)])))

    if is_segment:
        if svc in ('tray', 'busway'):
            elem = model.create_entity('IfcCableCarrierSegment', GlobalId=ifcopenshell.guid.new(), Name=name, ObjectType=obj_type, ObjectPlacement=placement, Representation=shape)
        else:
            elem = model.create_entity('IfcPipeSegment', GlobalId=ifcopenshell.guid.new(), Name=name, ObjectType=obj_type, ObjectPlacement=placement, Representation=shape)
    elif cls == "furniture":
        elem = model.create_entity('IfcFurniture', GlobalId=ifcopenshell.guid.new(), Name=name, ObjectType=obj_type, ObjectPlacement=placement, Representation=shape)
    else:
        elem = model.create_entity('IfcBuildingElementProxy', GlobalId=ifcopenshell.guid.new(), Name=name, ObjectType=obj_type, ObjectPlacement=placement, Representation=shape)
    return elem

# 1. Floor Slab
create_box(27000, 21000, 300, 13500, 10500, -300, name="Slab", obj_type="Slab")

# 2. Columns
columns_data = [
    (8442, 8370), (16808, 8370), (25213, 8370),
    (8442, 16758), (16808, 16758), (25213, 16758)
]
for i, (cx, cy) in enumerate(columns_data):
    create_box(600, 600, 3600, cx, cy, 0, name=f"Column-{i+1}", obj_type="Column")

# 3. CRAHs: in-row 600x1200x2000 (A-601), perimeter 1200x900x2000.
crahs_data = [
    (4500, 2996, "CRAH-A01"),
    (9500, 3001, "CRAH-A02"),
    (15900, 2997, "CRAH-A03"),
    (4500, 5992, "CRAH-B01"),
    (9700, 5996, "CRAH-B02"),
    (16500, 5998, "CRAH-B03"),
    (3900, 8378, "CRAH-C01"),
    (9300, 8380, "CRAH-C02"),
    (14900, 8396, "CRAH-C03"),
    (4500, 11011, "CRAH-D01"),
    (9700, 11376, "CRAH-D02"),
    (16500, 11374, "CRAH-D03"),
    (4500, 13734, "CRAH-E01"),
    (9500, 13740, "CRAH-E02"),
    (15900, 13740, "CRAH-E03"),
    (4500, 16765, "CRAH-F01"),
    (9300, 16775, "CRAH-F02"),
    (17500, 16771, "CRAH-F03")
]
for cx, cy, tag in crahs_data:
    create_box(600, 1200, 2000, cx, cy, 0, name=tag, obj_type="CRAH")
for cx, cy, tag in [
    (1236, 469, "CRAH-01"), (9622, 467, "CRAH-02"),
    (17402, 467, "CRAH-03"), (25783, 469, "CRAH-04"),
]:
    create_box(1200, 900, 2000, cx, cy, 0, name=tag, obj_type="CRAH")

# 4. PDUs
pdus_data = [
    (21410, 2797, "PDU-01"), (21984, 6160, "PDU-02"), (21597, 8174, "PDU-03"),
    (21979, 11563, "PDU-04"), (21405, 13556, "PDU-05"), (22397, 16950, "PDU-06")
]
for cx, cy, tag in pdus_data:
    create_box(800, 1000, 2000, cx, cy, 0, name=tag, obj_type="PDU")

# 5. Cabinets: 128 official racks (A-601 bay sequence), IfcFurniture / "Rack".
# (id, width, centre x, centre y)
racks_data = [
    ("A01", 600, 2100, 3000),
    ("A02", 600, 2700, 3000),
    ("A03", 600, 3300, 3000),
    ("A04", 600, 3900, 3000),
    ("A05", 600, 5100, 3000),
    ("A06", 600, 5700, 3000),
    ("A07", 600, 6300, 3000),
    ("A08", 800, 7000, 3000),
    ("A09", 600, 7700, 3000),
    ("A10", 600, 8300, 3000),
    ("A11", 600, 8900, 3000),
    ("A12", 600, 11700, 3000),
    ("A13", 600, 12300, 3000),
    ("A14", 600, 12900, 3000),
    ("A15", 600, 13500, 3000),
    ("A16", 600, 14100, 3000),
    ("A17", 600, 14700, 3000),
    ("A18", 600, 16500, 3000),
    ("A19", 600, 17100, 3000),
    ("A20", 600, 17700, 3000),
    ("A21", 600, 18300, 3000),
    ("A22", 600, 18900, 3000),
    ("B01", 600, 2100, 6000),
    ("B02", 600, 2700, 6000),
    ("B03", 600, 3300, 6000),
    ("B04", 600, 3900, 6000),
    ("B05", 600, 5100, 6000),
    ("B06", 600, 5700, 6000),
    ("B07", 600, 6300, 6000),
    ("B08", 600, 6900, 6000),
    ("B09", 600, 7500, 6000),
    ("B10", 800, 8200, 6000),
    ("B11", 800, 9000, 6000),
    ("B12", 600, 11700, 6000),
    ("B13", 600, 12300, 6000),
    ("B14", 600, 12900, 6000),
    ("B15", 600, 13500, 6000),
    ("B16", 600, 14100, 6000),
    ("B17", 600, 14700, 6000),
    ("B18", 600, 15300, 6000),
    ("B19", 600, 17100, 6000),
    ("B20", 600, 17700, 6000),
    ("B21", 600, 18300, 6000),
    ("B22", 600, 18900, 6000),
    ("B23", 600, 19500, 6000),
    ("C01", 600, 2100, 8400),
    ("C02", 600, 2700, 8400),
    ("C03", 600, 3300, 8400),
    ("C04", 600, 4500, 8400),
    ("C05", 600, 5100, 8400),
    ("C06", 600, 5700, 8400),
    ("C07", 600, 6300, 8400),
    ("C08", 600, 6900, 8400),
    ("C09", 600, 7500, 8400),
    ("C10", 800, 11800, 8400),
    ("C11", 600, 12500, 8400),
    ("C12", 600, 13100, 8400),
    ("C13", 600, 13700, 8400),
    ("C14", 600, 14300, 8400),
    ("C15", 600, 16100, 8400),
    ("C16", 600, 17900, 8400),
    ("C17", 600, 18500, 8400),
    ("C18", 600, 19100, 8400),
    ("D01", 600, 2100, 11400),
    ("D02", 600, 2700, 11400),
    ("D03", 600, 3300, 11400),
    ("D04", 600, 3900, 11400),
    ("D05", 600, 5100, 11400),
    ("D06", 600, 5700, 11400),
    ("D07", 600, 6300, 11400),
    ("D08", 800, 7000, 11400),
    ("D09", 800, 7800, 11400),
    ("D10", 600, 8500, 11400),
    ("D11", 600, 9100, 11400),
    ("D12", 600, 11700, 11400),
    ("D13", 600, 12300, 11400),
    ("D14", 600, 12900, 11400),
    ("D15", 600, 13500, 11400),
    ("D16", 600, 14100, 11400),
    ("D17", 600, 14700, 11400),
    ("D18", 600, 15300, 11400),
    ("D19", 600, 17100, 11400),
    ("D20", 600, 17700, 11400),
    ("D21", 600, 18300, 11400),
    ("D22", 600, 18900, 11400),
    ("D23", 600, 19500, 11400),
    ("E01", 600, 2100, 13800),
    ("E02", 600, 2700, 13800),
    ("E03", 600, 3300, 13800),
    ("E04", 600, 3900, 13800),
    ("E05", 600, 5100, 13800),
    ("E06", 600, 5700, 13800),
    ("E07", 600, 6300, 13800),
    ("E08", 600, 6900, 13800),
    ("E09", 600, 7500, 13800),
    ("E10", 800, 8200, 13800),
    ("E11", 600, 8900, 13800),
    ("E12", 600, 11700, 13800),
    ("E13", 600, 12300, 13800),
    ("E14", 600, 12900, 13800),
    ("E15", 600, 13500, 13800),
    ("E16", 600, 14100, 13800),
    ("E17", 600, 14700, 13800),
    ("E18", 600, 16500, 13800),
    ("E19", 600, 17100, 13800),
    ("E20", 600, 17700, 13800),
    ("E21", 600, 18300, 13800),
    ("E22", 600, 18900, 13800),
    ("F01", 600, 2100, 16800),
    ("F02", 600, 2700, 16800),
    ("F03", 600, 3300, 16800),
    ("F04", 600, 3900, 16800),
    ("F05", 600, 5100, 16800),
    ("F06", 600, 5700, 16800),
    ("F07", 600, 6300, 16800),
    ("F08", 600, 6900, 16800),
    ("F09", 600, 7500, 16800),
    ("F10", 800, 11800, 16800),
    ("F11", 800, 12600, 16800),
    ("F12", 600, 13300, 16800),
    ("F13", 600, 13900, 16800),
    ("F14", 600, 14500, 16800),
    ("F15", 600, 15100, 16800),
    ("F16", 600, 15700, 16800),
    ("F17", 600, 18100, 16800),
    ("F18", 600, 18700, 16800),
    ("F19", 600, 19300, 16800),
    ("F20", 600, 19900, 16800),
]
for rid, w, cx, cy in racks_data:
    create_box(w, 1000, 2000, cx, cy, 0, name=f"Rack-{rid}", obj_type="Rack", cls="furniture")

# 6. MEP Routes (第 3 轮分层：tray 头顶 z=2940、busway 地板下 z=-600、
# CHW 头顶 z=2600；干管取 agent 的短版，tray 干管北端延到 F 馈线北缘
# 18677.5——F tray 移到 18336 后，干管只到 17800 会断连）。
# tray 干管 y 468..18677.5（长 18209.5）；busway 干管 y 468..17800；
# CHW 干管 y 552.15..17800（南沿墙北缘到 F 排头北缘）。
create_box(683, 18209.5, 127, 500, 9572.75, 2940, name="Tray-WestTrunk", obj_type="CableTray", is_segment=True, svc="tray")
create_box(128, 17332, 147, 1100, 9134, -600, name="Busway-WestTrunk", obj_type="Busway", is_segment=True, svc="busway")
create_box(168.3, 17247.85, 168.3, 1500, 9176.075, 2600, name="CHW-WestTrunk", obj_type="CHW", is_segment=True, svc="chw")

south_perim_len = 26000 - 1584.15
create_box(south_perim_len, 168.3, 168.3, (1584.15 + 26000) / 2, 468, 2600, name="CHW-SouthPerimeter", obj_type="CHW", is_segment=True, svc="chw")

ROW_Y = {'A': 3000, 'B': 6000, 'C': 8400, 'D': 11400, 'E': 13800, 'F': 16800}
TRAY_Y = {'A': 3746, 'B': 6746, 'C': 9936, 'D': 12146, 'E': 14546, 'F': 18336}
CHW_Y = {'A': 3000, 'B': 6000, 'C': 9200, 'D': 11400, 'E': 13800, 'F': 17600}
ROW_END = {'A': 19200, 'B': 19800, 'C': 19400, 'D': 19800, 'E': 19200, 'F': 20200}
CHW_END = {'A': 15900, 'B': 16500, 'C': 14900, 'D': 16500, 'E': 15900, 'F': 17500}
X_START = 1800

for r_name in "ABCDEF":
    y_c = CHW_Y[r_name]
    orig_y = ROW_Y[r_name]
    opt_len = ROW_END[r_name] - X_START
    cx_mid_opt = (X_START + ROW_END[r_name]) / 2

    create_box(opt_len, 683, 127, cx_mid_opt, TRAY_Y[r_name], 2940, name=f"Tray-Row-{r_name}", obj_type="CableTray", is_segment=True, svc="tray")
    feed_start_x = 500 + 341.5
    feed_len_t = X_START - feed_start_x
    create_box(feed_len_t, 683, 127, (feed_start_x + X_START) / 2, TRAY_Y[r_name], 2940, name=f"Tray-Feed-{r_name}", obj_type="CableTray", is_segment=True, svc="tray")

    create_box(opt_len, 128, 147, cx_mid_opt, orig_y, -600, name=f"Busway-Row-{r_name}", obj_type="Busway", is_segment=True, svc="busway")
    b_start_x = 1100 + 64
    b_len = X_START - b_start_x
    create_box(b_len, 128, 147, (b_start_x + X_START) / 2, orig_y, -600, name=f"Busway-Feed-{r_name}", obj_type="Busway", is_segment=True, svc="busway")

    chw_len = CHW_END[r_name] - X_START
    cx_mid_chw = (X_START + CHW_END[r_name]) / 2
    create_box(chw_len, 168.3, 168.3, cx_mid_chw, y_c, 2600, name=f"CHW-Row-{r_name}", obj_type="CHW", is_segment=True, svc="chw")
    c_start_x = 1500 + 84.15
    c_len = X_START - c_start_x
    create_box(c_len, 168.3, 168.3, (c_start_x + X_START) / 2, y_c, 2600, name=f"CHW-Feed-{r_name}", obj_type="CHW", is_segment=True, svc="chw")

all_crahs = [(cx, cy, tag) for cx, cy, tag in crahs_data] + [
    (1236, 469, "CRAH-01"), (9622, 467, "CRAH-02"),
    (17402, 467, "CRAH-03"), (25783, 469, "CRAH-04"),
]
for ccx, ccy, ctag in all_crahs:
    if ccy < 1500:
        # 南沿墙 CRAH：drop 直接贴南沿墙（y=468）——但 CRAH-01 例外：
        # 它的 drop 在 x=1236，南沿墙从 x=1584.15 才开始，drop 够不着
        # 南沿墙，必须建一根 279.85 mm 的水平支管向东接到 CHW 西干管
        # （31 次 agent 的做法，官方 clash=0 已验证）；其余三台
        # （x=9622/17402/25783）在南沿墙 x 范围内，drop 直接贴墙。
        if ctag == "CRAH-01":
            # 支管向东接到 CHW 西干管的西缘（x=1500-84.15=1415.85），
            # 长 179.85 mm——31 次 agent 的干管在 x=1600，支管 279.85
            # 刚好到它西缘；本轮干管移到 x=1500，支管必须同步缩到
            # 1415.85，否则支管伸进干管 100 mm、y 再搭 1 mm，SEP 撞 1 处。
            create_box(179.85, 168.3, 168.3, (1236 + 1415.85) / 2, ccy, 2600, name=f"CHW-Branch-{ctag}", obj_type="CHW", is_segment=True, svc="chw")
    else:
        orig_y = next(ROW_Y[r] for r in "ABCDEF" if abs(ccy - ROW_Y[r]) < 800)
        hdr_y = CHW_Y[next(r for r in "ABCDEF" if ROW_Y[r] == orig_y)]
        target_y = hdr_y - 84.15 if ccy < hdr_y else hdr_y + 84.15
        if abs(ccy - hdr_y) > 84.15:
            branch_len = abs(ccy - target_y)
            create_box(168.3, branch_len, 168.3, ccx, (target_y + ccy) / 2, 2600, name=f"CHW-Branch-{ctag}", obj_type="CHW", is_segment=True, svc="chw")
    create_box(50.0, 50.0, 600.0, ccx, ccy, 2000.0, name=f"CHW-Drop-{ctag}", obj_type="CHW", is_segment=True, svc="chw")

model.write(OUT_PATH)
print("Model written to", OUT_PATH)
