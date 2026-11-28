import sys
import os
import math
import ifcopenshell
import ifcopenshell.validate

def create_box_extrusion(model, w, d, h, cx, cy, z):
    profile = model.create_entity(
        'IfcRectangleProfileDef',
        ProfileType='AREA',
        XDim=float(w),
        YDim=float(d)
    )
    placement = model.create_entity(
        'IfcAxis2Placement3D',
        Location=model.create_entity('IfcCartesianPoint', Coordinates=[float(cx), float(cy), float(z)]),
        Axis=model.create_entity('IfcDirection', DirectionRatios=[0.0, 0.0, 1.0]),
        RefDirection=model.create_entity('IfcDirection', DirectionRatios=[1.0, 0.0, 0.0])
    )
    solid = model.create_entity(
        'IfcExtrudedAreaSolid',
        SweptArea=profile,
        Position=placement,
        ExtrudedDirection=model.create_entity('IfcDirection', DirectionRatios=[0.0, 0.0, 1.0]),
        Depth=float(h)
    )
    return solid

def create_segment(model, storey, context, name, object_type, segment_type, w, d, h, cx, cy, z):
    solid = create_box_extrusion(model, w, d, h, cx, cy, z)
    shape_repr = model.create_entity(
        'IfcShapeRepresentation',
        ContextOfItems=context,
        RepresentationIdentifier='Body',
        RepresentationType='SweptSolid',
        Items=[solid]
    )
    prod_repr = model.create_entity(
        'IfcProductDefinitionShape',
        Representations=[shape_repr]
    )
    placement = model.create_entity(
        'IfcLocalPlacement',
        PlacementRelTo=storey.ObjectPlacement,
        RelativePlacement=model.create_entity(
            'IfcAxis2Placement3D',
            Location=model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0, 0.0]),
            Axis=model.create_entity('IfcDirection', DirectionRatios=[0.0, 0.0, 1.0]),
            RefDirection=model.create_entity('IfcDirection', DirectionRatios=[1.0, 0.0, 0.0])
        )
    )
    if segment_type in ('tray', 'busway'):
        seg = model.create_entity(
            'IfcCableCarrierSegment',
            GlobalId=ifcopenshell.guid.new(),
            Name=name,
            ObjectType=object_type,
            ObjectPlacement=placement,
            Representation=prod_repr
        )
    elif segment_type == 'pipe':
        seg = model.create_entity(
            'IfcPipeSegment',
            GlobalId=ifcopenshell.guid.new(),
            Name=name,
            ObjectType=object_type,
            ObjectPlacement=placement,
            Representation=prod_repr
        )
    else:
        seg = model.create_entity(
            'IfcBuildingElementProxy',
            GlobalId=ifcopenshell.guid.new(),
            Name=name,
            ObjectType=object_type,
            ObjectPlacement=placement,
            Representation=prod_repr
        )
    return seg

def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "output/model.ifc"
    
    model = ifcopenshell.file(schema='IFC4')
    
    project = model.create_entity('IfcProject', GlobalId=ifcopenshell.guid.new(), Name='DataHallProject')
    length_unit = model.create_entity('IfcSIUnit', UnitType='LENGTHUNIT', Prefix='MILLI', Name='METRE')
    plane_angle_unit = model.create_entity('IfcSIUnit', UnitType='PLANEANGLEUNIT', Name='RADIAN')
    unit_assignment = model.create_entity('IfcUnitAssignment', Units=[length_unit, plane_angle_unit])
    project.UnitsInContext = unit_assignment
    
    site = model.create_entity('IfcSite', GlobalId=ifcopenshell.guid.new(), Name='DataHallSite')
    building = model.create_entity('IfcBuilding', GlobalId=ifcopenshell.guid.new(), Name='DataHallBuilding')
    storey = model.create_entity('IfcBuildingStorey', GlobalId=ifcopenshell.guid.new(), Name='GroundFloor')
    
    model.create_entity('IfcRelAggregates', GlobalId=ifcopenshell.guid.new(), RelatingObject=project, RelatedObjects=[site])
    model.create_entity('IfcRelAggregates', GlobalId=ifcopenshell.guid.new(), RelatingObject=site, RelatedObjects=[building])
    model.create_entity('IfcRelAggregates', GlobalId=ifcopenshell.guid.new(), RelatingObject=building, RelatedObjects=[storey])
    
    context = model.create_entity(
        'IfcGeometricRepresentationContext',
        ContextIdentifier='Model',
        ContextType='Model',
        CoordinateSpaceDimension=3,
        Precision=0.01,
        WorldCoordinateSystem=model.create_entity(
            'IfcAxis2Placement3D',
            Location=model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0, 0.0])
        )
    )
    
    contained_elements = []

    # 1. Slab
    slab_solid = create_box_extrusion(model, 27000, 21000, 300, 13500, 10500, -300)
    slab_repr = model.create_entity('IfcShapeRepresentation', ContextOfItems=context, RepresentationIdentifier='Body', RepresentationType='SweptSolid', Items=[slab_solid])
    slab_prod_repr = model.create_entity('IfcProductDefinitionShape', Representations=[slab_repr])
    slab_placement = model.create_entity('IfcLocalPlacement', PlacementRelTo=storey.ObjectPlacement, RelativePlacement=model.create_entity('IfcAxis2Placement3D', Location=model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0, 0.0])))
    slab = model.create_entity('IfcSlab', GlobalId=ifcopenshell.guid.new(), Name='FloorSlab', ObjectType='Floor', ObjectPlacement=slab_placement, Representation=slab_prod_repr)
    contained_elements.append(slab)

    # 2. Columns
    columns_data = [
        {"x": 8442, "y": 8370},
        {"x": 16808, "y": 8370},
        {"x": 25213, "y": 8370},
        {"x": 8442, "y": 16758},
        {"x": 16808, "y": 16758},
        {"x": 25213, "y": 16758}
    ]
    for i, c in enumerate(columns_data):
        col_solid = create_box_extrusion(model, 600, 600, 3000, c["x"], c["y"], 0)
        col_repr = model.create_entity('IfcShapeRepresentation', ContextOfItems=context, RepresentationIdentifier='Body', RepresentationType='SweptSolid', Items=[col_solid])
        col_prod_repr = model.create_entity('IfcProductDefinitionShape', Representations=[col_repr])
        col_placement = model.create_entity('IfcLocalPlacement', PlacementRelTo=storey.ObjectPlacement, RelativePlacement=model.create_entity('IfcAxis2Placement3D', Location=model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0, 0.0])))
        col = model.create_entity('IfcColumn', GlobalId=ifcopenshell.guid.new(), Name=f"Column-{i+1}", ObjectType='Column', ObjectPlacement=col_placement, Representation=col_prod_repr)
        contained_elements.append(col)

    # 3. PDUs
    pdus_data = [
        {"x": 21410, "y": 2797, "tag": "PDU-01"},
        {"x": 21984, "y": 6160, "tag": "PDU-02"},
        {"x": 21597, "y": 8174, "tag": "PDU-03"},
        {"x": 21979, "y": 11563, "tag": "PDU-04"},
        {"x": 21405, "y": 13556, "tag": "PDU-05"},
        {"x": 22397, "y": 16950, "tag": "PDU-06"}
    ]
    for pdu in pdus_data:
        pdu_solid = create_box_extrusion(model, 800, 1000, 2000, pdu["x"], pdu["y"], 0)
        pdu_repr = model.create_entity('IfcShapeRepresentation', ContextOfItems=context, RepresentationIdentifier='Body', RepresentationType='SweptSolid', Items=[pdu_solid])
        pdu_prod_repr = model.create_entity('IfcProductDefinitionShape', Representations=[pdu_repr])
        pdu_placement = model.create_entity('IfcLocalPlacement', PlacementRelTo=storey.ObjectPlacement, RelativePlacement=model.create_entity('IfcAxis2Placement3D', Location=model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0, 0.0])))
        p = model.create_entity('IfcDistributionControlElement', GlobalId=ifcopenshell.guid.new(), Name=pdu["tag"], ObjectType='PDU', ObjectPlacement=pdu_placement, Representation=pdu_prod_repr)
        contained_elements.append(p)

    # 4. CRAHs
    crahs_data = [
        {"x": 9622, "y": 467, "tag": "CRAH-02", "type": "perimeter"},
        {"x": 17402, "y": 467, "tag": "CRAH-03", "type": "perimeter"},
        {"x": 1236, "y": 469, "tag": "CRAH-01", "type": "perimeter"},
        {"x": 25783, "y": 469, "tag": "CRAH-04", "type": "perimeter"},
        {"x": 4528, "y": 2996, "type": "in-row", "tag": "CRAH-A01"},
        {"x": 15914, "y": 2997, "type": "in-row", "tag": "CRAH-A03"},
        {"x": 9515, "y": 3001, "type": "in-row", "tag": "CRAH-A02"},
        {"x": 4527, "y": 5992, "type": "in-row", "tag": "CRAH-B01"},
        {"x": 9712, "y": 5996, "type": "in-row", "tag": "CRAH-B02"},
        {"x": 16528, "y": 5998, "type": "in-row", "tag": "CRAH-B03"},
        {"x": 3929, "y": 8378, "type": "in-row", "tag": "CRAH-C01"},
        {"x": 9327 + 200, "y": 8380, "type": "in-row", "tag": "CRAH-C02"},
        {"x": 14923, "y": 8396, "type": "in-row", "tag": "CRAH-C03"},
        {"x": 4527, "y": 11011, "type": "in-row", "tag": "CRAH-D01"},
        {"x": 16525, "y": 11374, "type": "in-row", "tag": "CRAH-D03"},
        {"x": 9713, "y": 11376, "type": "in-row", "tag": "CRAH-D02"},
        {"x": 4521, "y": 13734, "type": "in-row", "tag": "CRAH-E01"},
        {"x": 9509, "y": 13740, "type": "in-row", "tag": "CRAH-E02"},
        {"x": 15922, "y": 13740, "type": "in-row", "tag": "CRAH-E03"},
        {"x": 4528, "y": 16765, "type": "in-row", "tag": "CRAH-F01"},
        {"x": 17516 + 200, "y": 16771, "type": "in-row", "tag": "CRAH-F03"},
        {"x": 9329 + 200, "y": 16775, "type": "in-row", "tag": "CRAH-F02"}
    ]
    for crah in crahs_data:
        crah_solid = create_box_extrusion(model, 1200, 900, 2000, crah["x"], crah["y"], 0)
        crah_repr = model.create_entity('IfcShapeRepresentation', ContextOfItems=context, RepresentationIdentifier='Body', RepresentationType='SweptSolid', Items=[crah_solid])
        crah_prod_repr = model.create_entity('IfcProductDefinitionShape', Representations=[crah_repr])
        crah_placement = model.create_entity('IfcLocalPlacement', PlacementRelTo=storey.ObjectPlacement, RelativePlacement=model.create_entity('IfcAxis2Placement3D', Location=model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0, 0.0])))
        cr = model.create_entity('IfcFlowTerminal', GlobalId=ifcopenshell.guid.new(), Name=crah["tag"], ObjectType='CRAH', ObjectPlacement=crah_placement, Representation=crah_prod_repr)
        contained_elements.append(cr)

    # 5. Racks
    rows_data = [
        {"name": "A", "y_centre": 3000, "x_start": 1800, "x_end": 19200},
        {"name": "B", "y_centre": 6000, "x_start": 1800, "x_end": 19800},
        {"name": "C", "y_centre": 8400, "x_start": 1800, "x_end": 19200},
        {"name": "D", "y_centre": 11400, "x_start": 1800, "x_end": 19800},
        {"name": "E", "y_centre": 13800, "x_start": 1800, "x_end": 19200},
        {"name": "F", "y_centre": 16800, "x_start": 1800, "x_end": 20400}
    ]
    
    for row in rows_data:
        r_name = row["name"]
        y_c = row["y_centre"]
        x_s = row["x_start"]
        x_e = row["x_end"]
        row_crahs = [c for c in crahs_data if c.get("type") == "in-row" and abs(c["y"] - y_c) < 500]
        
        x_curr = x_s
        idx = 1
        while x_curr + 300 <= x_e:
            cx = x_curr + 300
            skipped = any(abs(cx - cc["x"]) < 900 and abs(y_c - cc["y"]) < 950 for cc in row_crahs)
            skipped = skipped or any(abs(cx - col["x"]) < 450 and abs(y_c - col["y"]) < 450 for col in columns_data)
            if not skipped:
                rack_solid = create_box_extrusion(model, 600, 1000, 2000, cx, y_c, 0)
                rack_repr = model.create_entity('IfcShapeRepresentation', ContextOfItems=context, RepresentationIdentifier='Body', RepresentationType='SweptSolid', Items=[rack_solid])
                rack_prod_repr = model.create_entity('IfcProductDefinitionShape', Representations=[rack_repr])
                rack_placement = model.create_entity('IfcLocalPlacement', PlacementRelTo=storey.ObjectPlacement, RelativePlacement=model.create_entity('IfcAxis2Placement3D', Location=model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0, 0.0])))
                rack = model.create_entity('IfcBuildingElementProxy', GlobalId=ifcopenshell.guid.new(), Name=f"Rack-{r_name}{idx:02d}", ObjectType='Rack', ObjectPlacement=rack_placement, Representation=rack_prod_repr)
                contained_elements.append(rack)
            x_curr += 600
            idx += 1

    # 6. MEP Routing:
    trunk_length_tb = 15000.0
    trunk_cy_tb = 10000.0

    # Tray under floor (Z = -600)
    create_segment(model, storey, context, "Tray-WestTrunk", "CableTray", "tray", 541, trunk_length_tb, 127, 424.5, trunk_cy_tb, -600)
    for row in rows_data:
        r_name = row["name"]
        y_c = row["y_centre"]
        x_e = row["x_end"]
        length_t = x_e - 700
        cx_t = (700 + x_e) / 2.0
        create_segment(model, storey, context, f"Tray-Header-{r_name}", "CableTray", "tray", length_t, 683, 127, cx_t, y_c, -600)

    # Busway overhead (Z = 2950)
    create_segment(model, storey, context, "Busway-WestTrunk", "Busway", "tray", 128, trunk_length_tb, 147, 1100, trunk_cy_tb, 2950)
    for row in rows_data:
        r_name = row["name"]
        y_c = row["y_centre"]
        x_e = row["x_end"]
        length_b = x_e - 1169
        cx_b = (1169 + x_e) / 2.0
        create_segment(model, storey, context, f"Busway-Header-{r_name}", "Busway", "tray", length_b, 128, 147, cx_b, y_c + 400, 2950)

    # CHW overhead at Z = 2650 (trunk from Y = 551.15 to 17500, length = 16948.85)
    chw_trunk_len = 16948.85
    chw_trunk_cy = (551.15 + 17500) / 2.0
    create_segment(model, storey, context, "CHW-WestTrunk", "CHW", "pipe", 168.3, chw_trunk_len, 168.3, 1284.15, chw_trunk_cy, 2650)
    create_segment(model, storey, context, "CHW-SouthPerimeter", "CHW", "pipe", 24600, 168.3, 168.3, 13500, 467, 2650)

    for row in rows_data:
        r_name = row["name"]
        y_c = row["y_centre"]
        x_e = row["x_end"]
        length_c = (x_e - 84.15) - (1368.3 + 84.15)
        cx_c = ((1368.3 + 84.15) + x_e - 84.15) / 2.0
        y_header = 9000 if r_name == 'C' else (17400 if r_name == 'F' else y_c)
        create_segment(model, storey, context, f"CHW-Header-{r_name}", "CHW", "pipe", length_c, 168.3, 168.3, cx_c, y_header, 2650)

    for crah in crahs_data:
        cx, cy = crah["x"], crah["y"]
        if crah.get("type") != "perimeter":
            row_y = min([r["y_centre"] for r in rows_data], key=lambda ry: abs(ry - cy))
            header_y = 9000 if abs(row_y - 8400) < 100 else (17400 if abs(row_y - 16800) < 100 else row_y)
            if abs(cy - header_y) > 84.15:
                if cy < header_y:
                    y_start = cy
                    y_end = header_y - 84.15
                else:
                    y_start = cy
                    y_end = header_y + 84.15
                branch_len = abs(y_end - y_start)
                branch_cy = (y_start + y_end) / 2.0
                create_segment(model, storey, context, f"CHW-Branch-{crah['tag']}", "CHW", "pipe", 168.3, branch_len, 168.3, cx, branch_cy, 2650)
        
        drop_h = 2650 - 2000.0
        create_segment(model, storey, context, f"CHW-Drop-{crah['tag']}", "CHW", "pipe", 168.3, 168.3, drop_h, cx, cy, 2000.0)

    model.create_entity(
        'IfcRelContainedInSpatialStructure',
        GlobalId=ifcopenshell.guid.new(),
        RelatingStructure=storey,
        RelatedElements=contained_elements
    )

    class _L:
        def __init__(self): self.errors = []
        def error(self, *a, **k): self.errors.append((a, k))
    _log = _L()
    ifcopenshell.validate.validate(model, _log, express_rules=True)
    assert not _log.errors, _log.errors[:5]

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    model.write(out_path)
    print(f"Successfully generated {out_path}")

if __name__ == '__main__':
    main()
