import sys
import math
import ifcopenshell
import ifcopenshell.guid
import ifcopenshell.validate

def generate_model(out_path):
    model = ifcopenshell.file(schema='IFC4')
    
    # 1. Units
    project = model.create_entity('IfcProject', GlobalId=ifcopenshell.guid.new(), Name='DataHallProject')
    length_unit = model.create_entity('IfcSIUnit', UnitType='LENGTHUNIT', Prefix='MILLI', Name='METRE')
    plane_angle_unit = model.create_entity('IfcSIUnit', UnitType='PLANEANGLEUNIT', Name='RADIAN')
    unit_assignment = model.create_entity('IfcUnitAssignment', Units=[length_unit, plane_angle_unit])
    project.UnitsInContext = unit_assignment

    context = model.create_entity('IfcGeometricRepresentationContext',
        ContextIdentifier='Model',
        ContextType='Model',
        CoordinateSpaceDimension=3,
        Precision=1e-5,
        WorldCoordinateSystem=model.create_entity('IfcAxis2Placement3D',
            Location=model.create_entity('IfcCartesianPoint', Coordinates=(0.0, 0.0, 0.0)),
            Axis=model.create_entity('IfcDirection', DirectionRatios=(0.0, 0.0, 1.0)),
            RefDirection=model.create_entity('IfcDirection', DirectionRatios=(1.0, 0.0, 0.0))
        )
    )

    site = model.create_entity('IfcSite', GlobalId=ifcopenshell.guid.new(), Name='DataHallSite')
    building = model.create_entity('IfcBuilding', GlobalId=ifcopenshell.guid.new(), Name='DataHallBuilding')
    storey = model.create_entity('IfcBuildingStorey', GlobalId=ifcopenshell.guid.new(), Name='GroundFloor', Elevation=0.0)

    def rel_agg(parent, children):
        return model.create_entity('IfcRelAggregates', GlobalId=ifcopenshell.guid.new(), RelatingObject=parent, RelatedObjects=children)
    
    rel_agg(project, [site])
    rel_agg(site, [building])
    rel_agg(building, [storey])

    contained_elements = []

    def create_box(w, d, h, cx, cy, z, name='Box', object_type='CableTray', ifc_class='IfcCableCarrierSegment'):
        point = model.create_entity('IfcCartesianPoint', Coordinates=(float(cx), float(cy), float(z)))
        dir_z = model.create_entity('IfcDirection', DirectionRatios=(0.0, 0.0, 1.0))
        dir_x = model.create_entity('IfcDirection', DirectionRatios=(1.0, 0.0, 0.0))
        placement3d = model.create_entity('IfcAxis2Placement3D', Location=point, Axis=dir_z, RefDirection=dir_x)
        local_placement = model.create_entity('IfcLocalPlacement', PlacementRelTo=None, RelativePlacement=placement3d)

        prof = model.create_entity('IfcRectangleProfileDef', ProfileType='AREA', XDim=float(w), YDim=float(d))
        extr_dir = model.create_entity('IfcDirection', DirectionRatios=(0.0, 0.0, 1.0))
        solid = model.create_entity('IfcExtrudedAreaSolid',
            SweptArea=prof,
            Position=model.create_entity('IfcAxis2Placement3D',
                Location=model.create_entity('IfcCartesianPoint', Coordinates=(0.0, 0.0, 0.0)),
                Axis=dir_z,
                RefDirection=dir_x
            ),
            ExtrudedDirection=extr_dir,
            Depth=float(h)
        )
        shape_repr = model.create_entity('IfcShapeRepresentation',
            ContextOfItems=context,
            RepresentationIdentifier='Body',
            RepresentationType='SweptSolid',
            Items=[solid]
        )
        prod_repr = model.create_entity('IfcProductDefinitionShape', Representations=[shape_repr])
        element = model.create_entity(ifc_class,
            GlobalId=ifcopenshell.guid.new(),
            Name=name,
            ObjectType=object_type,
            ObjectPlacement=local_placement,
            Representation=prod_repr
        )
        contained_elements.append(element)
        return element

    # 1. Floor slab (z = -300 to 0)
    create_box(27000, 21000, 300, 13500, 10500, -300, name='FloorSlab', object_type='Slab', ifc_class='IfcSlab')

    row_y = {"A": 3000, "B": 6000, "C": 8400, "D": 11400, "E": 13800, "F": 16800}

    # 2. Official Racks (128 cabinets)
    official_racks = {
        "A": [("A01", "C1", 1800, 2400), ("A02", "C1", 2400, 3000), ("A03", "C1", 3000, 3600), ("A04", "C1", 3600, 4200), ("A05", "C1", 4830, 5400), ("A06", "C1", 5400, 6000), ("A07", "C1", 6000, 6600), ("A08", "N1", 6600, 7400), ("A09", "C1", 7400, 8000), ("A10", "C1", 8000, 8600), ("A11", "C1", 8600, 9200), ("A12", "C1", 11400, 12000), ("A13", "C1", 12000, 12600), ("A14", "C1", 12600, 13200), ("A15", "C1", 13200, 13800), ("A16", "C1", 13800, 14400), ("A17", "C1", 14400, 15000), ("A18", "C1", 16230, 16800), ("A19", "C1", 16800, 17400), ("A20", "C1", 17400, 18000), ("A21", "C1", 18000, 18600), ("A22", "C1", 18600, 19200)],
        "B": [("B01", "C1", 1800, 2400), ("B02", "C1", 2400, 3000), ("B03", "C1", 3000, 3600), ("B04", "C1", 3600, 4200), ("B05", "C1", 4830, 5400), ("B06", "C1", 5400, 6000), ("B07", "C1", 6000, 6600), ("B08", "C1", 6600, 7200), ("B09", "C1", 7200, 7800), ("B10", "N1", 7800, 8600), ("B11", "N1", 8600, 9400), ("B12", "C1", 11400, 12000), ("B13", "C1", 12000, 12600), ("B14", "C1", 12600, 13200), ("B15", "C1", 13200, 13800), ("B16", "C1", 13800, 14400), ("B17", "C1", 14400, 15000), ("B18", "C1", 15000, 15600), ("B19", "C1", 16830, 17400), ("B20", "C1", 17400, 18000), ("B21", "C1", 18000, 18600), ("B22", "C1", 18600, 19200), ("B23", "C1", 19200, 19800)],
        "C": [("C01", "C1", 1800, 2400), ("C02", "C1", 2400, 3000), ("C03", "C1", 3000, 3600), ("C04", "C1", 4230, 4800), ("C05", "C1", 4800, 5400), ("C06", "C1", 5400, 6000), ("C07", "C1", 6000, 6600), ("C08", "C1", 6600, 7200), ("C09", "C1", 7200, 7800), ("C10", "N1", 11400, 12200), ("C11", "C1", 12200, 12800), ("C12", "C1", 12800, 13400), ("C13", "C1", 13400, 14000), ("C14", "C1", 14000, 14600), ("C15", "C1", 15800, 16400), ("C16", "C1", 17600, 18200), ("C17", "C1", 18200, 18800), ("C18", "C1", 18800, 19400)],
        "D": [("D01", "C1", 1800, 2400), ("D02", "C1", 2400, 3000), ("D03", "C1", 3000, 3600), ("D04", "C1", 3600, 4200), ("D05", "C1", 4830, 5400), ("D06", "C1", 5400, 6000), ("D07", "C1", 6000, 6600), ("D08", "N1", 6600, 7400), ("D09", "N1", 7400, 8200), ("D10", "C1", 8200, 8800), ("D11", "C1", 8800, 9400), ("D12", "C1", 11400, 12000), ("D13", "C1", 12000, 12600), ("D14", "C1", 12600, 13200), ("D15", "C1", 13200, 13800), ("D16", "C1", 13800, 14400), ("D17", "C1", 14400, 15000), ("D18", "C1", 15000, 15600), ("D19", "C1", 16830, 17400), ("D20", "C1", 17400, 18000), ("D21", "C1", 18000, 18600), ("D22", "C1", 18600, 19200), ("D23", "C1", 19200, 19800)],
        "E": [("E01", "C1", 1800, 2400), ("E02", "C1", 2400, 3000), ("E03", "C1", 3000, 3600), ("E04", "C1", 3600, 4200), ("E05", "C1", 4830, 5400), ("E06", "C1", 5400, 6000), ("E07", "C1", 6000, 6600), ("E08", "C1", 6600, 7200), ("E09", "C1", 7200, 7800), ("E10", "N1", 7800, 8600), ("E11", "C1", 8600, 9200), ("E12", "C1", 11400, 12000), ("E13", "C1", 12000, 12600), ("E14", "C1", 12600, 13200), ("E15", "C1", 13200, 13800), ("E16", "C1", 13800, 14400), ("E17", "C1", 14400, 15000), ("E18", "C1", 16230, 16800), ("E19", "C1", 16800, 17400), ("E20", "C1", 17400, 18000), ("E21", "C1", 18000, 18600), ("E22", "C1", 18600, 19200)],
        "F": [("F01", "C1", 1800, 2400), ("F02", "C1", 2400, 3000), ("F03", "C1", 3000, 3600), ("F04", "C1", 3600, 4200), ("F05", "C1", 4830, 5400), ("F06", "C1", 5400, 6000), ("F07", "C1", 6000, 6600), ("F08", "C1", 6600, 7200), ("F09", "C1", 7200, 7800), ("F10", "N1", 11400, 12200), ("F11", "N1", 12200, 13000), ("F12", "C1", 13000, 13600), ("F13", "C1", 13600, 14200), ("F14", "C1", 14200, 14800), ("F15", "C1", 14800, 15400), ("F16", "C1", 15400, 16000), ("F17", "C1", 17830, 18400), ("F18", "C1", 18400, 19000), ("F19", "C1", 19000, 19600), ("F20", "C1", 19600, 20200)],
    }

    for r_name, racks in official_racks.items():
        y = row_y[r_name]
        for tag, model_type, x0, x1 in racks:
            w = x1 - x0
            cx = (x0 + x1) / 2.0
            create_box(w, 1000, 2000, cx, y, 0, name=tag, object_type='Rack', ifc_class='IfcFurniture')

    # 3. Columns (6)
    columns_data = [
        {"x": 8442, "y": 7200}, {"x": 16808, "y": 7200}, {"x": 25213, "y": 7200},
        {"x": 8442, "y": 15400}, {"x": 16808, "y": 15400}, {"x": 25213, "y": 15400}
    ]
    for i, col in enumerate(columns_data):
        create_box(600, 600, 3600, col['x'], col['y'], 0, name=f'Column-{i+1}', object_type='Column', ifc_class='IfcColumn')

    # 4. PDUs (6)
    pdus_data = [
        {"x": 21410, "y": 2797, "tag": "PDU-01"}, {"x": 21984, "y": 6160, "tag": "PDU-02"},
        {"x": 21597, "y": 8174, "tag": "PDU-03"}, {"x": 21979, "y": 11563, "tag": "PDU-04"},
        {"x": 21405, "y": 13556, "tag": "PDU-05"}, {"x": 22397, "y": 16950, "tag": "PDU-06"}
    ]
    for pdu in pdus_data:
        create_box(800, 1000, 2000, pdu['x'], pdu['y'], 0, name=pdu['tag'], object_type='PDU', ifc_class='IfcElectricDistributionBoard')

    # 5. CRAHs (22)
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
        {"x": 9327, "y": 8380, "type": "in-row", "tag": "CRAH-C02"},
        {"x": 14923, "y": 8396, "type": "in-row", "tag": "CRAH-C03"},
        {"x": 4527, "y": 11011, "type": "in-row", "tag": "CRAH-D01"},
        {"x": 16525, "y": 11374, "type": "in-row", "tag": "CRAH-D03"},
        {"x": 9713, "y": 11376, "type": "in-row", "tag": "CRAH-D02"},
        {"x": 4521, "y": 13734, "type": "in-row", "tag": "CRAH-E01"},
        {"x": 9509, "y": 13740, "type": "in-row", "tag": "CRAH-E02"},
        {"x": 15922, "y": 13740, "type": "in-row", "tag": "CRAH-E03"},
        {"x": 4528, "y": 16765, "type": "in-row", "tag": "CRAH-F01"},
        {"x": 17516, "y": 16771, "type": "in-row", "tag": "CRAH-F03"},
        {"x": 9329, "y": 16775, "type": "in-row", "tag": "CRAH-F02"}
    ]
    for c in crahs_data:
        w_c = 1200 if c['type'] == 'perimeter' else 600
        d_c = 900 if c['type'] == 'perimeter' else 1000
        create_box(w_c, d_c, 2000, c['x'], c['y'], 0, name=c['tag'], object_type='CRAH', ifc_class='IfcFlowTerminal')

    # 6. MEP Routing helpers using create_box
    def create_run_x(x0, x1, y, z, w, h, name, svc):
        length = abs(x1 - x0)
        cx = (x0 + x1) / 2.0
        if_cls = 'IfcCableCarrierSegment' if svc in ('tray', 'busway') else 'IfcPipeSegment'
        obj_type = 'CableTray' if svc == 'tray' else ('Busway' if svc == 'busway' else 'CHW')
        return create_box(length, w, h, cx, y, z, name=name, object_type=obj_type, ifc_class=if_cls)

    def create_run_y(y0, y1, x, z, w, h, name, svc):
        length = abs(y1 - y0)
        cy = (y0 + y1) / 2.0
        if_cls = 'IfcCableCarrierSegment' if svc in ('tray', 'busway') else 'IfcPipeSegment'
        obj_type = 'CableTray' if svc == 'tray' else ('Busway' if svc == 'busway' else 'CHW')
        return create_box(w, length, h, x, cy, z, name=name, object_type=obj_type, ifc_class=if_cls)

    def create_drop(x, y, z_bottom, z_top, w, d, name, svc):
        h = z_top - z_bottom
        if_cls = 'IfcCableCarrierSegment' if svc in ('tray', 'busway') else 'IfcPipeSegment'
        obj_type = 'CableTray' if svc == 'tray' else ('Busway' if svc == 'busway' else 'CHW')
        return create_box(w, d, h, x, y, z_bottom, name=name, object_type=obj_type, ifc_class=if_cls)

    # Tray and Busway West trunks from y = 468 to 17800
    create_run_y(468, 17800, 400, 2950, 683, 127, 'Tray-WestTrunk', 'tray')
    create_run_y(468, 17800, 1100, 2780, 128, 147, 'Busway-WestTrunk', 'busway')
    
    # CHW West Trunk starting north of CHW-SouthPerimeter north face (y = 552.15 to 17800)
    create_run_y(552.15, 17800, 1600, 2600, 168.3, 168.3, 'CHW-WestTrunk', 'chw')

    tray_east_face = 741.5
    busway_east_face = 1164.0
    chw_east_face = 1684.15

    row_east_ends = {"A": 19200, "B": 19800, "C": 19400, "D": 19800, "E": 19200, "F": 20200}
    chw_half_width = 168.3 / 2.0

    for r_name, y_c in row_y.items():
        e_end = row_east_ends[r_name]
        create_run_x(1800, e_end, y_c + 300, 2950, 683, 127, f'Tray-Header-{r_name}', 'tray')
        create_run_x(1800, e_end, y_c - 300, 2780, 128, 147, f'Busway-Header-{r_name}', 'busway')
        create_run_x(1800, e_end, y_c, 2600, 168.3, 168.3, f'CHW-Header-{r_name}', 'chw')

        create_run_x(tray_east_face, 1800, y_c + 300, 2950, 683, 127, f'Tray-Feeder-{r_name}', 'tray')
        create_run_x(busway_east_face, 1800, y_c - 300, 2780, 128, 147, f'Busway-Feeder-{r_name}', 'busway')
        create_run_x(chw_east_face, 1800, y_c, 2600, 168.3, 168.3, f'CHW-Feeder-{r_name}', 'chw')

    # South perimeter CHW header at y = 468
    create_run_x(1515.85, 26000, 468, 2600, 168.3, 168.3, 'CHW-SouthPerimeter', 'chw')

    # Branch from CHW-WestTrunk to CRAH-01 (at x=1236, y=469)
    create_run_x(1236, 1515.85, 469, 2600, 168.3, 168.3, 'CHW-Branch-CRAH-01', 'chw')

    # CHW Drops & Branches to CRAHs
    for c in crahs_data:
        c_x = c['x']
        c_y = c['y']
        if c['type'] == 'perimeter':
            create_drop(c_x, c_y, 2000, 2600, 168.3, 168.3, f"CHW-Drop-{c['tag']}", 'chw')
        else:
            r_name = min(row_y, key=lambda r: abs(row_y[r] - c_y))
            r_y = row_y[r_name]
            if abs(c_y - r_y) > chw_half_width:
                branch_y0 = r_y + chw_half_width if c_y > r_y else r_y - chw_half_width
                create_run_y(branch_y0, c_y, c_x, 2600, 168.3, 168.3, f"CHW-Branch-{c['tag']}", 'chw')
            create_drop(c_x, c_y, 2000, 2600, 168.3, 168.3, f"CHW-Drop-{c['tag']}", 'chw')

    # Relate all elements to storey
    rel_contain = model.create_entity('IfcRelContainedInSpatialStructure',
        GlobalId=ifcopenshell.guid.new(),
        RelatingStructure=storey,
        RelatedElements=contained_elements
    )

    model.write(out_path)
    print(f"Wrote model to {out_path}")

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else "output/model.ifc"
    generate_model(out)
