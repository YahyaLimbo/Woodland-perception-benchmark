#!/usr/bin/env python3
"""
Script to fix URIs in woodland.sdf to use file:// protocol with absolute paths.
This is required because Gazebo's <include><uri> expects either:
  - A model directory (with model.config) in GZ_SIM_RESOURCE_PATH
  - A file:// absolute path to an SDF file

Since we have standalone SDF files, we need to use file:// URIs.
"""

import xml.etree.ElementTree as ET
import argparse
import os
import sys


def fix_woodland_uris(woodland_sdf_path, install_worlds_dir, urdf_dir):
    """
    Fix all URIs in woodland.sdf to use file:// absolute paths.

    Args:
        woodland_sdf_path: Path to the woodland.sdf file to modify
        install_worlds_dir: Absolute path to the installed worlds directory
        urdf_dir: Absolute path to the installed urdf directory
    """
    # Register namespace to avoid ns0: prefixes
    ET.register_namespace('', '')

    tree = ET.parse(woodland_sdf_path)
    root = tree.getroot()

    world = root.find("world")
    if world is None:
        print("Error: 'world' tag not found in SDF file.")
        sys.exit(1)

    modified_count = 0
    removed_count = 0

    # Process all include elements
    includes_to_remove = []
    for include in world.findall("include"):
        uri_elem = include.find("uri")
        if uri_elem is None:
            continue

        uri_text = uri_elem.text
        if uri_text is None:
            continue

        # Skip if already a file:// URI with correct path
        if uri_text.startswith("file://") and install_worlds_dir in uri_text:
            continue

        # Remove URDF/robot includes - robot is spawned separately via launch file
        if "urdf" in uri_text.lower():
            includes_to_remove.append(include)
            removed_count += 1
            name_elem = include.find("name")
            name = name_elem.text if name_elem is not None else "unknown"
            print(f"  Removing robot include '{name}' (spawned via launch file): {uri_text}")
            continue

        # Handle model SDF files
        # Extract just the filename/relative path
        if uri_text.startswith("file://"):
            # Extract path after file://
            old_path = uri_text[7:]
            # Get just the filename or relative path
            if "worlds/" in old_path:
                relative_path = old_path.split("worlds/")[-1]
            else:
                relative_path = os.path.basename(old_path)
        else:
            relative_path = uri_text

        # Build new file:// URI
        new_uri = f"file://{os.path.join(install_worlds_dir, relative_path)}"
        uri_elem.text = new_uri
        modified_count += 1
        print(f"  Fixed URI: {uri_text} -> {new_uri}")

    # Remove marked includes (robot/URDF)
    for include in includes_to_remove:
        world.remove(include)

    # Write the modified XML back to the file
    tree.write(woodland_sdf_path, encoding="utf-8", xml_declaration=True)
    print(f"Modified {modified_count} URIs, removed {removed_count} includes in {woodland_sdf_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Fix URIs in woodland.sdf to use file:// absolute paths"
    )
    parser.add_argument(
        "--install-prefix",
        required=True,
        help="Install prefix path (e.g., /tmp/build_ws/install/mini_bot_pkg/share/mini_bot_pkg)"
    )
    parser.add_argument(
        "--woodland-sdf",
        help="Path to woodland.sdf (default: <install-prefix>/worlds/woodland.sdf)"
    )

    args = parser.parse_args()

    install_prefix = args.install_prefix
    worlds_dir = os.path.join(install_prefix, "worlds")
    urdf_dir = os.path.join(install_prefix, "urdf")

    if args.woodland_sdf:
        woodland_sdf = args.woodland_sdf
    else:
        woodland_sdf = os.path.join(worlds_dir, "woodland.sdf")

    if not os.path.exists(woodland_sdf):
        print(f"Error: woodland.sdf not found at {woodland_sdf}")
        sys.exit(1)

    print(f"Fixing URIs in: {woodland_sdf}")
    print(f"  Worlds dir: {worlds_dir}")
    print(f"  URDF dir: {urdf_dir}")

    fix_woodland_uris(woodland_sdf, worlds_dir, urdf_dir)


if __name__ == "__main__":
    main()
