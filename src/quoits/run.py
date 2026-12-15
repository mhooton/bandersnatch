#!/usr/bin/env python3
"""
Astronomy pipeline runner with YAML configuration support.
"""

import argparse
import os
import sys
import logging
import logging.handlers
from pathlib import Path
import yaml

from quoits.instrument import load_instrument
from quoits.reduction import Reducer
from astropy.io import fits

from quoits.create_lists import create_lists
from quoits.master_calibrations import make_master_calibration
from quoits.reduce_science import reduce_science_frames
from quoits.utils import OLD_RUNS, RUNS, find_targets, find_flat_filters, runs_dir
from quoits.bad_pixel_map import make_bad_pixel_map


def load_config(config_path):
    """Load and validate YAML configuration file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        print(f"Error: Config file '{config_path}' not found.")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"Error parsing YAML config file: {e}")
        sys.exit(1)


def load_targets_config(config_dir):
    """Load targets.yaml configuration file."""
    targets_config_path = config_dir / "targets.yaml"
    try:
        with open(targets_config_path, 'r') as f:
            targets_config = yaml.safe_load(f)
        return targets_config
    except FileNotFoundError:
        print(f"Error: Targets config file '{targets_config_path}' not found.")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"Error parsing targets YAML config file: {e}")
        sys.exit(1)


def find_target_config_for_date(targets_config, target_name, observation_date):
    """
    Find the appropriate target configuration for a given target and observation date.

    Parameters:
    -----------
    targets_config : dict
        Targets configuration dictionary
    target_name : str
        Target name (e.g., 'Sp0830+0947')
    observation_date : str
        Observation date in YYYYMMDD format

    Returns:
    --------
    dict or None : Target configuration dictionary, or None if not found
    """
    logger = logging.getLogger(__name__)

    if not targets_config or 'targets' not in targets_config:
        return None

    if target_name not in targets_config['targets']:
        logger.debug("Target %s not found in targets config", target_name)
        return None

    target_config = targets_config['targets'][target_name]

    # Check if this is the new date-based format (list) or legacy format (dict)
    if isinstance(target_config, list):
        # New date-based format - find the most recent start_date that is <= observation_date
        best_match = None
        best_start_date = None

        for entry in target_config:
            start_date = entry['start_date']
            if start_date <= observation_date:
                if best_start_date is None or start_date > best_start_date:
                    best_match = entry
                    best_start_date = start_date

        if best_match:
            logger.info("Found target config for %s (date %s): using config from %s",
                        target_name, observation_date, best_start_date)
            return best_match
        else:
            logger.error("No suitable target config found for %s on date %s",
                         target_name, observation_date)
            return None
    else:
        # Legacy format - return the config directly
        logger.warning("Using legacy format for target %s. Consider updating to date-based format.", target_name)
        return target_config


def build_instrument(config, config_dir):
    """Load the Instrument for this run, honouring date-config overrides."""
    inst_settings = config['instrument_settings']
    try:
        instrument = load_instrument(
            inst_settings['inst'], config_dir,
            detector=inst_settings.get('detector'),
            raw_dir_override=config.get('paths', {}).get('raw_dir'))
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"Error loading instrument config: {exc}")
        sys.exit(1)

    # Deprecated: image_extension used to live in the date config.
    legacy_ext = config.get('calibration_params', {}).get('image_extension')
    if legacy_ext is not None and not config.get('_ext_warned'):
        if instrument.config.get('detectors') is None:
            instrument.detector.hdu = legacy_ext
        logging.getLogger(__name__).warning(
            "calibration_params.image_extension is deprecated; declare the HDU "
            "under 'detectors' in %s.yaml instead", inst_settings['inst'])
        config['_ext_warned'] = True
    config['instrument_config'] = instrument.legacy_config()
    return instrument


def target_coordinates(target, target_info):
    """Sky position from a ``targets.yaml`` entry, or None when it has none.

    Text is read as hours and degrees ("20:57:04.4", "+31:39:40"), numbers as
    degrees. YAML turns an unquoted 20:57:04 into the number 75424, so a number
    outside the possible range gets an error that mentions the quotes.
    """
    ra, dec = target_info.get('ra'), target_info.get('dec')
    if ra is None or dec is None:
        return None

    from astropy.coordinates import SkyCoord
    import astropy.units as u
    try:
        if isinstance(ra, str):
            return SkyCoord(ra, dec, unit=(u.hourangle, u.deg))
        ra, dec = float(ra), float(dec)
        if not (0 <= ra <= 360 and -90 <= dec <= 90):
            raise ValueError("outside the range of coordinates in degrees")
        return SkyCoord(ra, dec, unit=u.deg)
    except Exception as exc:
        raise ValueError(
            f"Cannot read the coordinates of '{target}' in targets.yaml "
            f"(ra: {ra}, dec: {dec}): {exc}. Write them in quotes as "
            f"hours and degrees, e.g. ra: \"20:57:04.4\" and "
            f"dec: \"+31:39:40\", or as plain numbers in degrees.") from exc


def check_time_inputs(targets, targets_config, observation_date, instrument):
    """Stop now if the frame times could not be converted to BJD.

    Cameras whose headers already give a barycentric time need nothing. For any
    other, the correction is up to 8.3 minutes and depends on the target's
    coordinates and the observatory, so a run without them is refused before
    any frame is read.
    """
    if not instrument.needs_barycentric_correction:
        return

    if instrument.location is None:
        raise ValueError(
            f"{instrument.name}.yaml has no observatory position, which is "
            f"needed to convert the frame times to BJD. Add a line such as "
            f"observatory: {{lat: 28.76, lon: -17.88, height: 2348}}")

    missing = []
    for target in targets:
        info = find_target_config_for_date(targets_config, target, observation_date)
        # A target with no entry at all is reported when positions are resolved.
        if info is not None and target_coordinates(target, info) is None:
            missing.append(target)
    if missing:
        raise ValueError(
            f"No ra and dec in targets.yaml for: {', '.join(missing)}. "
            f"{instrument.name} frame times are not barycentric, and without "
            f"the target's coordinates they could be wrong by up to 8.3 "
            f"minutes. Add, for example, ra: \"20:57:04.4\" and "
            f"dec: \"+31:39:40\" to each entry.")


def resolve_target_positions(date_config, targets_config, all_targets,
                             instrument=None):
    """
    Resolve target positions and tracking stars using targets.yaml configuration.
    Now supports both dictionary and list formats for star0_positions, with dictionary
    format determining which targets to process.

    Parameters:
    -----------
    date_config : dict
        Date-specific configuration containing star0_positions
    targets_config : dict
        Targets configuration from targets.yaml
    all_targets : list
        List of all target names found in the file system

    Returns:
    --------
    tuple : (targets_to_process, initial_positions, tracking_stars)
        Lists of targets to process, their initial positions, and tracking stars
    """
    logger = logging.getLogger(__name__)

    star0_positions = date_config['centroid_settings']['star0_positions']
    observation_date = date_config['instrument_settings']['date']

    # Check if star0_positions is a dictionary or list (backward compatibility)
    if isinstance(star0_positions, dict):
        # New dictionary format - extract targets from dictionary keys
        targets_to_process = list(star0_positions.keys())
        logger.info("Using dictionary format for star0_positions")
        logger.info("Targets specified for processing: %s", targets_to_process)

        # Validate that all specified targets exist in the file system
        missing_targets = [target for target in targets_to_process if target not in all_targets]
        if missing_targets:
            error_msg = f"Targets specified in star0_positions not found in file system: {missing_targets}"
            logger.error(error_msg)
            raise ValueError(error_msg)

        # Log any targets being skipped
        skipped_targets = [target for target in all_targets if target not in targets_to_process]
        if skipped_targets:
            logger.info("Skipping targets not specified in star0_positions: %s", skipped_targets)

    else:
        # Legacy list format - use all targets in alphabetical order
        targets_to_process = sorted(all_targets)
        logger.info("Using legacy list format for star0_positions")
        logger.warning("List format for star0_positions is deprecated. Consider using dictionary format.")

        # Validate that we have the right number of star0 positions
        if len(star0_positions) != len(targets_to_process):
            error_msg = (f"Mismatch: found {len(targets_to_process)} targets but {len(star0_positions)} "
                         f"star0_positions in config. Targets: {targets_to_process}")
            logger.error(error_msg)
            raise ValueError(error_msg)

    initial_positions = []
    tracking_stars = []
    target_coords = []

    logger.info("Resolving positions for %d targets using targets.yaml", len(targets_to_process))

    for i, target in enumerate(targets_to_process):
        logger.debug("Processing target %d: %s", i, target)

        # Find the appropriate target configuration for this date
        target_info = find_target_config_for_date(targets_config, target, observation_date)

        if target_info is None:
            error_msg = f"No suitable target configuration found for '{target}' on date {observation_date}"
            logger.error(error_msg)
            raise KeyError(error_msg)

        # Get date-specific star 0 position based on format
        if isinstance(star0_positions, dict):
            date_star0_pos = star0_positions[target]
        else:
            date_star0_pos = star0_positions[i]
        logger.debug("Date-specific star 0 position for %s: %s", target, date_star0_pos)

        # Get reference positions from targets.yaml
        reference_positions = target_info['all_star_positions']
        reference_star0_pos = reference_positions[0]
        logger.debug("Reference star 0 position for %s: %s", target, reference_star0_pos)

        # Calculate offset
        dx = date_star0_pos[0] - reference_star0_pos[0]
        dy = date_star0_pos[1] - reference_star0_pos[1]
        logger.debug("Calculated offset for %s: dx=%.1f, dy=%.1f", target, dx, dy)

        # Apply offset to all star positions
        adjusted_positions = []
        for ref_pos in reference_positions:
            adjusted_pos = [ref_pos[0] + dx, ref_pos[1] + dy]
            adjusted_positions.append(adjusted_pos)

        logger.debug("Adjusted positions for %s: %s", target, adjusted_positions)

        # Get tracking star index
        tracking_star = target_info['tracking_star']

        # Validate tracking star index
        if tracking_star >= len(reference_positions):
            error_msg = (f"Invalid tracking_star index {tracking_star} for target '{target}'. "
                         f"Target has {len(reference_positions)} stars (indices 0-{len(reference_positions) - 1})")
            logger.error(error_msg)
            raise ValueError(error_msg)

        logger.debug("Tracking star for %s: %d", target, tracking_star)

        # Configured positions are eyeballed on raw frames; the pipeline works
        # on trimmed images. Convert once, here, and say so in the log.
        if instrument is not None:
            if instrument.coordinates == 'raw' and instrument.detector.trim:
                logger.info(instrument.describe_coord_conversion(
                    target, adjusted_positions))
            adjusted_positions = instrument.to_trimmed_coords(
                adjusted_positions).tolist()

        # Sky coordinates, used only where frame times need the barycentric
        # correction. check_time_inputs has already refused a run lacking them.
        coord = None
        if instrument is not None and instrument.needs_barycentric_correction:
            coord = target_coordinates(target, target_info)
            if coord is not None:
                logger.info("Target %s at %s (used for the BJD correction)",
                            target, coord.to_string('hmsdms'))

        initial_positions.append(adjusted_positions)
        tracking_stars.append(tracking_star)
        target_coords.append(coord)

    logger.info("Successfully resolved positions for %d targets", len(targets_to_process))
    return targets_to_process, initial_positions, tracking_stars, target_coords


def copy_config_files(config_path, targets_config, targets_used, outdir, config):
    """
    Copy configuration files to the log directory for record keeping.

    Parameters:
    -----------
    config_path : Path
        Path to the original date configuration file
    targets_config : dict
        Full targets configuration dictionary
    targets_used : list
        List of target names that were processed in this run
    outdir : Path
        Output directory for the run
    config : dict
        Date configuration dictionary
    """
    logger = logging.getLogger(__name__)

    # Get log directory from config
    logging_config = config.get('logging', {})
    log_dir = logging_config.get('log_dir', 'logs')
    log_directory = outdir / log_dir

    try:
        # Copy the date config file
        date_config_dest = log_directory / config_path.name
        import shutil
        shutil.copy2(config_path, date_config_dest)
        logger.info(f"Copied date config to: {date_config_dest}")

        # Create filtered targets config with only the targets used in this run
        if targets_config and targets_used:
            observation_date = config['instrument_settings']['date']
            filtered_targets_config = {'targets': {}}

            for target in targets_used:
                if target in targets_config['targets']:
                    target_config = targets_config['targets'][target]

                    # If it's the new date-based format, include only the relevant date entry
                    if isinstance(target_config, list):
                        # Find the config that was actually used for this date
                        from quoits.run import find_target_config_for_date  # Import the function we just created
                        used_config = find_target_config_for_date(targets_config, target, observation_date)
                        if used_config:
                            # Store as the new format but only with the used entry
                            filtered_targets_config['targets'][target] = [used_config]
                    else:
                        # Legacy format - copy as-is
                        filtered_targets_config['targets'][target] = target_config

            # Write filtered targets config
            targets_config_dest = log_directory / "targets_used.yaml"
            with open(targets_config_dest, 'w') as f:
                yaml.dump(filtered_targets_config, f, default_flow_style=False, indent=2)

            logger.info(f"Created filtered targets config: {targets_config_dest}")
            logger.info(f"Targets included: {list(filtered_targets_config['targets'].keys())}")
        else:
            logger.debug("No targets configuration to copy (centroiding/photometry not enabled)")

    except Exception as e:
        logger.error(f"Failed to copy configuration files: {e}")
        # Don't raise - this is not critical for pipeline operation


def setup_logging(config, outdir):
    """Set up logging configuration based on config file and output directory."""
    logging_config = config.get('logging', {})
    inst_settings = config.get('instrument_settings', {})

    # Extract logging settings with defaults
    log_level = getattr(logging, logging_config.get('level', 'INFO').upper())
    console_output = logging_config.get('console_output', True)
    file_output = logging_config.get('file_output', True)
    log_dir = logging_config.get('log_dir', 'logs')
    log_filename_pattern = logging_config.get('log_filename', '{inst}_{date}_{run}.log')
    max_file_size_mb = logging_config.get('max_file_size_mb', 50)
    backup_count = logging_config.get('backup_count', 5)
    log_format = logging_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Create formatter
    formatter = logging.Formatter(log_format)

    # Get root logger
    logger = logging.getLogger()
    logger.setLevel(log_level)

    # Clear any existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # Set up console handler
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # Set up file handler
    if file_output:
        # Create log directory
        log_directory = outdir / log_dir
        log_directory.mkdir(exist_ok=True)

        # Generate log filename
        log_filename = log_filename_pattern.format(
            inst=inst_settings.get('inst', 'unknown'),
            date=inst_settings.get('date', 'unknown'),
            run=inst_settings.get('run', 'unknown')
        )
        log_filepath = log_directory / log_filename

        # Create rotating file handler
        file_handler = logging.handlers.RotatingFileHandler(
            log_filepath,
            maxBytes=max_file_size_mb * 1024 * 1024,  # Convert MB to bytes
            backupCount=backup_count
        )
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        logger.info(f"Logging to file: {log_filepath}")

    return logger


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        prog="quoits run",
        description="Run astronomy data reduction pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('config',
                        help='Path to YAML configuration file (searches in topdir/quoits_runs/configs/ if not found locally)')

    # Override options
    parser.add_argument('--date', help='Override observation date (YYYYMMDD)')
    parser.add_argument('--inst', help='Override instrument name')
    parser.add_argument('--run', help='Override run number')
    parser.add_argument('--topdir',
                        help='Override paths.topdir, the folder holding '
                             'Observations/ and quoits_runs/')
    parser.add_argument('--detector',
                        help='Override which detector to process (multi-detector '
                             'instruments only)')
    parser.add_argument('--print-paths', action='store_true',
                        help='Print the resolved paths for this config and exit. '
                             'Used by batch_run.sh so that the directory layout '
                             'is defined in one place only.')

    # Processing step flags - use separate attributes to avoid conflicts
    parser.add_argument('--make-lists', action='store_true',
                        help='Force enable making file lists')
    parser.add_argument('--no-make-lists', action='store_true',
                        help='Force disable making file lists')

    parser.add_argument('--make-bias', action='store_true',
                        help='Force enable making master bias')
    parser.add_argument('--no-make-bias', action='store_true',
                        help='Force disable making master bias')

    parser.add_argument('--make-dark', action='store_true',
                        help='Force enable making master dark')
    parser.add_argument('--no-make-dark', action='store_true',
                        help='Force disable making master dark')

    parser.add_argument('--make-flat', action='store_true',
                        help='Force enable making master flat')
    parser.add_argument('--no-make-flat', action='store_true',
                        help='Force disable making master flat')

    parser.add_argument('--make-bpm', action='store_true',
                        help='Force enable making bad pixel map')
    parser.add_argument('--no-make-bpm', action='store_true',
                        help='Force disable making bad pixel map')

    parser.add_argument('--reduce-science', action='store_true',
                        help='Force enable science frame reduction')
    parser.add_argument('--no-reduce-science', action='store_true',
                        help='Force disable science frame reduction')

    parser.add_argument('--centroid', action='store_true',
                        help='Force enable centroiding')
    parser.add_argument('--no-centroid', action='store_true',
                        help='Force disable centroiding')

    parser.add_argument('--photometry', action='store_true',
                        help='Force enable aperture photometry')
    parser.add_argument('--no-photometry', action='store_true',
                        help='Force disable aperture photometry')

    parser.add_argument('--run-analysis', action='store_true',
                        help='Force enable post-processing analysis and plots')
    parser.add_argument('--no-run-analysis', action='store_true',
                        help='Force disable post-processing analysis and plots')

    parser.add_argument('--skip-existing-bias', action='store_true',
                        help='Skip creating master bias if it already exists')
    parser.add_argument('--no-skip-existing-bias', action='store_true',
                        help='Force create master bias even if it exists')

    parser.add_argument('--skip-existing-dark', action='store_true',
                        help='Skip creating master dark if it already exists')
    parser.add_argument('--no-skip-existing-dark', action='store_true',
                        help='Force create master dark even if it exists')

    parser.add_argument('--skip-existing-flat', action='store_true',
                        help='Skip creating master flat if it already exists')
    parser.add_argument('--no-skip-existing-flat', action='store_true',
                        help='Force create master flat even if it exists')

    parser.add_argument('--skip-existing-lists', action='store_true',
                        help='Skip creating file lists if they already exist')
    parser.add_argument('--no-skip-existing-lists', action='store_true',
                        help='Force create file lists even if they exist')

    parser.add_argument('--boxsize', type=int,
                        help='Override centroiding boxsize')

    parser.add_argument('--aper-min', type=int,
                        help='Override minimum aperture radius')
    parser.add_argument('--aper-max', type=int,
                        help='Override maximum aperture radius')

    # Logging options
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Enable verbose (DEBUG) logging')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='Enable quiet (WARNING) logging')
    parser.add_argument('--log-file', help='Override log file location')
    parser.add_argument('--console-only', action='store_true',
                        help='Log to console only (no file output)')

    return parser.parse_args()


def merge_config_with_args(config, args):
    """Merge command line arguments with config file settings."""
    # Override basic settings if provided
    if args.date:
        config['instrument_settings']['date'] = args.date
    if args.inst:
        config['instrument_settings']['inst'] = args.inst
    if args.run:
        config['instrument_settings']['run'] = args.run
    if getattr(args, 'detector', None):
        config['instrument_settings']['detector'] = args.detector
    if getattr(args, 'topdir', None):
        config['paths']['topdir'] = args.topdir

    # Update run_name (always generated from inst and date)
    inst = config['instrument_settings']['inst']
    date = config['instrument_settings']['date']
    config['instrument_settings']['run_name'] = f"{inst}_{date}"

    # Override processing flags if explicitly set
    processing_flags = config['processing_flags']

    # Check for enable/disable flag pairs
    if args.make_lists:
        processing_flags['to_make_lists'] = True
    elif args.no_make_lists:
        processing_flags['to_make_lists'] = False

    if args.make_bias:
        processing_flags['to_make_master_bias'] = True
    elif args.no_make_bias:
        processing_flags['to_make_master_bias'] = False

    if args.make_dark:
        processing_flags['to_make_master_dark'] = True
    elif args.no_make_dark:
        processing_flags['to_make_master_dark'] = False

    if args.make_flat:
        processing_flags['to_make_master_flat'] = True
    elif args.no_make_flat:
        processing_flags['to_make_master_flat'] = False

    if args.make_bpm:
        processing_flags['to_make_bad_pixel_map'] = True
    elif args.no_make_bpm:
        processing_flags['to_make_bad_pixel_map'] = False

    if args.reduce_science:
        processing_flags['to_reduce_science_images'] = True
    elif args.no_reduce_science:
        processing_flags['to_reduce_science_images'] = False

    if args.centroid:
        processing_flags['to_centroid'] = True
    elif args.no_centroid:
        processing_flags['to_centroid'] = False

    if args.photometry:
        processing_flags['to_aperture_photometry'] = True
    elif args.no_photometry:
        processing_flags['to_aperture_photometry'] = False

    if args.run_analysis:
        processing_flags['to_run_analysis'] = True
    elif args.no_run_analysis:
        processing_flags['to_run_analysis'] = False

    # Override skip existing calibration flags if explicitly set
    calib_params = config['calibration_params']

    if args.skip_existing_bias:
        calib_params['skip_existing_bias'] = True
    elif args.no_skip_existing_bias:
        calib_params['skip_existing_bias'] = False

    if args.skip_existing_dark:
        calib_params['skip_existing_dark'] = True
    elif args.no_skip_existing_dark:
        calib_params['skip_existing_dark'] = False

    if args.skip_existing_flat:
        calib_params['skip_existing_flat'] = True
    elif args.no_skip_existing_flat:
        calib_params['skip_existing_flat'] = False

    if args.skip_existing_lists:
        calib_params['skip_existing_lists'] = True
    elif args.no_skip_existing_lists:
        calib_params['skip_existing_lists'] = False

        # Override centroiding settings if specified
    if args.boxsize:
        config['centroid_settings']['boxsize'] = args.boxsize

    # Override photometry settings if specified
    if args.aper_min:
        config['photometry_settings']['aper_min'] = args.aper_min
    if args.aper_max:
        config['photometry_settings']['aper_max'] = args.aper_max

    # Override logging settings if specified
    if args.verbose:
        config.setdefault('logging', {})['level'] = 'DEBUG'
    elif args.quiet:
        config.setdefault('logging', {})['level'] = 'WARNING'

    if args.console_only:
        config.setdefault('logging', {})['file_output'] = False

    if args.log_file:
        config.setdefault('logging', {})['log_filename'] = Path(args.log_file).name
        config.setdefault('logging', {})['log_dir'] = str(Path(args.log_file).parent)

    return config


def _first_science_file(outdir, run, target):
    """First entry of a target's science list, for reading the filter."""
    with open(outdir / "calib" / f"{run}_image_{target}.list") as f:
        return f.readline().strip()


def build_reducer(instrument, outdir, run, target, bad_pixel_map):
    """The calibration chain for one target, with its master frames loaded."""
    from quoits.streaming_processor import load_calibration_frames
    filter_name = instrument.read_meta(
        _first_science_file(outdir, run, target)).filter
    frames = load_calibration_frames(instrument, outdir, run, filter_name)
    fringe_template = None
    if 'fringe' in instrument.steps:
        from quoits.master_calibrations import load_fringe_map
        fringe_template = load_fringe_map(
            outdir / "calib" / f"{run}_fringe_map_{filter_name}.fits",
            instrument, filter_name,
            expected_shape=frames['flat'].shape if 'flat' in frames else None)
    return Reducer(instrument, frames, bad_pixel_map=bad_pixel_map,
                   fringe_template=fringe_template)


def calibrated_image_loader(instrument, outdir, run, target, bad_pixel_map):
    """A function that returns the calibrated image for a path in centroids.fits.

    When reduction, centroiding and photometry run together the calibrated
    images are not kept, and centroids.fits names the raw ones. Those are
    calibrated here as they are read, so repeating only the photometry measures
    the same images as the full run did.
    """
    from astropy.table import Table

    def was_saved(path):
        # reduce_science and the streaming processor both save calibrated
        # images as {target}/{run}/proc{name}.
        path = Path(path)
        return (path.name.startswith('proc')
                and path.parts[-3:-1] == (target, str(run)))

    table = Table.read(outdir / target / "centroiding" / "centroids.fits")
    reducer = None
    if not all(was_saved(str(path)) for path in table['File']):
        logging.getLogger(__name__).info(
            "The calibrated images of %s were not kept; calibrating the raw "
            "ones again as they are measured", target)
        reducer = build_reducer(instrument, outdir, run, target, bad_pixel_map)

    def load(path):
        if was_saved(path):
            with fits.open(path) as hdul:
                return hdul[0].data.astype(float)
        return reducer.reduce(instrument.open_frame(path))[0]

    return load


def setup_paths(config, instrument):
    """Resolve the raw and output directories for this run.

    The raw-directory layout is the instrument's, so an instrument whose data
    is not laid out in the SPECULOOS way needs no code change here.
    """
    inst_settings = config['instrument_settings']
    topdir = Path(config['paths']['topdir']).expanduser()
    rawdir = instrument.raw_dir(topdir, inst_settings['date'])
    outdir = runs_dir(topdir) / inst_settings['run_name']
    return topdir, rawdir, outdir


def main():
    """Main pipeline execution function."""
    args = parse_arguments()

    # Handle config file path resolution
    config_path = Path(args.config)

    # If config path is not absolute, look in configs directory
    if not config_path.is_absolute() and not config_path.exists():
        # First, we need to get topdir from a default location or environment
        # For now, we'll use a fallback approach
        default_topdir = Path.home()  # Use user's home directory as fallback

        # Try to find topdir from common locations or use default
        potential_topdirs = [
            Path.home(),
            Path.cwd()
        ]

        found_config = False
        for topdir_candidate in potential_topdirs:
            configs_dir = runs_dir(topdir_candidate) / "configs"
            potential_config_path = configs_dir / config_path.name

            if potential_config_path.exists():
                config_path = potential_config_path
                found_config = True
                break

        if not found_config:
            # If not found in any configs directory, check current directory
            if not Path(args.config).exists():
                print(f"Error: Config file '{args.config}' not found in:")
                print(f"  - Current directory")
                for topdir_candidate in potential_topdirs:
                    configs_dir = runs_dir(topdir_candidate) / "configs"
                    print(f"  - {configs_dir}")
                sys.exit(1)

    config = load_config(config_path)
    config = merge_config_with_args(config, args)

    # Load instrument configuration
    config_dir = Path(config_path).parent
    config['_config_dir'] = str(config_dir)
    instrument = build_instrument(config, config_dir)

    # Extract configuration sections
    inst_settings = config['instrument_settings']
    proc_flags = config['processing_flags']
    calib_params = config['calibration_params']
    centroid_settings = config['centroid_settings']
    photometry_settings = config['photometry_settings']
    # path_settings = config['paths']

    # Set up paths with staging support
    topdir, rawdir, outdir = setup_paths(config, instrument)

    if getattr(args, 'print_paths', False):
        print(f"INST={instrument.name}")
        print(f"DETECTOR={instrument.detector.name}")
        print(f"DATE={inst_settings['date']}")
        print(f"RUN={inst_settings['run']}")
        print(f"RUN_NAME={inst_settings['run_name']}")
        print(f"TOPDIR={topdir}")
        print(f"RAWDIR={rawdir}")
        print(f"OUTDIR={outdir}")
        return

    caldir = outdir / "calib"

    os.makedirs(outdir, exist_ok=True)

    # Set up logging (must be done after creating outdir)
    logger = setup_logging(config, outdir)

    # Log which config file was used
    logger.info("Using config file: %s", config_path)
    logger.info("Using instrument config: %s (detector %s)",
                instrument.name, instrument.detector.name)
    logger.info("Reduction steps: %s", " -> ".join(instrument.steps))

    logger.info("=" * 60)
    logger.info(f"Starting astronomy pipeline for {inst_settings['inst']}")
    logger.info(f"Observation date: {inst_settings['date']}")
    logger.info(f"Run: {inst_settings['run']}")
    logger.info(f"Raw data directory: {rawdir}")
    logger.info(f"Output directory: {outdir}")
    logger.info("=" * 60)

    if (topdir / OLD_RUNS).is_dir() and (topdir / RUNS).is_dir():
        logger.warning("%s has both %s and %s; results are going in %s",
                       topdir, RUNS, OLD_RUNS, RUNS)

    # Log processing flags
    enabled_steps = [step for step, enabled in proc_flags.items() if enabled]
    logger.info(f"Enabled processing steps: {', '.join(enabled_steps)}")

    # Check what the frame times need before spending time on the calibrations.
    # The old list format does not name its targets, so it is checked later.
    star0_positions = centroid_settings['star0_positions']
    if ((proc_flags['to_centroid'] or proc_flags['to_aperture_photometry'])
            and isinstance(star0_positions, dict)):
        check_time_inputs(star0_positions, load_targets_config(config_dir),
                          inst_settings['date'], instrument)

    # Create file lists
    if proc_flags['to_make_lists']:
        skip_existing = calib_params.get('skip_existing_lists', False)

        # Check if key list files already exist
        calib_dir = outdir / "calib"
        key_list_files = [
            calib_dir / f"{inst_settings['run']}_bias.list",
            calib_dir / f"{inst_settings['run']}_dark.list"
        ]
        lists_exist = all(list_file.exists() for list_file in key_list_files)

        if skip_existing and lists_exist:
            logger.info("Skipping file list creation - key list files already exist")
        else:
            logger.info("Creating file lists...")
            try:
                _ = create_lists(
                    instrument, rawdir, outdir, inst_settings['run'],
                    topdir=topdir,
                    discard_n_first_science=inst_settings['discard_n_first_science'],
                    raw_dir_template=config.get('paths', {}).get('raw_dir'))
                logger.info("File lists created successfully")
            except Exception as e:
                logger.error(f"Failed to create file lists: {e}")
                raise

    # Make master bias
    if proc_flags['to_make_master_bias']:
        bias_file = outdir / 'calib' / f"{inst_settings['run']}_master_bias.fits"
        skip_existing = calib_params.get('skip_existing_bias', False)

        if skip_existing and bias_file.exists():
            logger.info("Skipping master bias creation - file already exists: %s", bias_file)
        else:
            logger.info("Creating master bias...")
            try:
                _ = make_master_calibration(
                    "bias", outdir, inst_settings['run'], instrument, config,
                    clip=calib_params['bias_MAD_clip'],
                    nlimit=calib_params['bias_MAD_nlimit'], config_dir=config_dir)
                logger.info("Master bias created successfully")
            except Exception as e:
                logger.error(f"Failed to create master bias: {e}")
                raise

    # Make master dark
    if proc_flags['to_make_master_dark']:
        dark_file = outdir / 'calib' / f"{inst_settings['run']}_master_dark.fits"
        skip_existing = calib_params.get('skip_existing_dark', False)

        if skip_existing and dark_file.exists():
            logger.info("Skipping master dark creation - file already exists: %s", dark_file)
        else:
            logger.info("Creating master dark...")
            try:
                _ = make_master_calibration(
                    "dark", outdir, inst_settings['run'], instrument, config,
                    clip=calib_params['dark_MAD_clip'],
                    nlimit=calib_params['dark_MAD_nlimit'], config_dir=config_dir)
                logger.info("Master dark created successfully")
            except Exception as e:
                logger.error(f"Failed to create master dark: {e}")
                raise

    # Make master flats - modify the loop to pass config
    if proc_flags['to_make_master_flat']:
        logger.info("Creating master flats...")
        try:
            filters = find_flat_filters(caldir, inst_settings['run'])
            logger.info(f"Found filters for flat creation: {filters}")

            # If no filters found, check master flats config for available filters
            if not filters:
                logger.warning("No flat field lists found for any filter")

                # Try to get filters from master flats config
                config_dir = Path(config_path).parent
                try:
                    with open(config_dir / "master_flats.yaml", 'r') as f:
                        master_flats_config = yaml.safe_load(f)
                    available_filters = list(master_flats_config.get('filters', {}).keys())

                    if available_filters:
                        logger.info("Found filters in master flats config: %s", available_filters)
                        skip_existing = calib_params.get('skip_existing_flat', False)

                        for filter in available_filters:
                            flat_file = outdir / 'calib' / f"{inst_settings['run']}_master_flat_{filter}.fits"

                            if skip_existing and flat_file.exists():
                                logger.info(
                                    f"Skipping master flat creation for filter {filter} - file already exists: %s",
                                    flat_file)
                            else:
                                logger.info(f"Processing filter {filter} from master flats config")
                                _ = make_master_calibration(
                                    "flat", outdir, inst_settings['run'],
                                    instrument, config, filter=filter,
                                    clip=calib_params['flat_MAD_clip'],
                                    nlimit=calib_params['flat_MAD_nlimit'],
                                    config_dir=config_dir)
                                logger.info(f"Master flat for filter {filter} processed successfully")
                    else:
                        raise ValueError("No filters found in flat lists or master flats config")
                except Exception as e:
                    logger.error("No flat field lists found and could not load master flats config: %s", e)
                    raise ValueError("No flat field files or master flats config found")
            else:
                # Process found filters normally
                for filter in filters:
                    # Process found filters normally
                    skip_existing = calib_params.get('skip_existing_flat', False)

                    for filter in filters:
                        flat_file = outdir / 'calib' / f"{inst_settings['run']}_master_flat_{filter}.fits"

                        if skip_existing and flat_file.exists():
                            logger.info(f"Skipping master flat creation for filter {filter} - file already exists: %s",
                                        flat_file)
                        else:
                            logger.info(f"Creating master flat for filter {filter}")
                            _ = make_master_calibration(
                                "flat", outdir, inst_settings['run'],
                                instrument, config, filter=filter,
                                clip=calib_params['flat_MAD_clip'],
                                nlimit=calib_params['flat_MAD_nlimit'],
                                config_dir=config_dir)
                            logger.info(f"Master flat for filter {filter} created successfully")

            logger.info("All master flats created successfully")
        except Exception as e:
            logger.error(f"Failed to create master flats: {e}")
            raise

    # Make fringe map(s)
    if 'fringe' in instrument.steps:
        if proc_flags.get('to_make_fringe_map', True):
            logger.info("Creating fringe map(s)...")
            filters = sorted({p.name.split('_fringe_')[1][:-len('.list')]
                              for p in caldir.glob(f"{inst_settings['run']}_fringe_*.list")})
            if not filters:
                # No frames this night; the config may still supply a map.
                filters = sorted(find_flat_filters(caldir, inst_settings['run']))
                logger.info("No fringe frame lists; will look for a configured "
                            "map for filter(s) %s", filters)
            for filter in filters:
                try:
                    _ = make_master_calibration(
                        "fringe", outdir, inst_settings['run'], instrument,
                        config, filter=filter, config_dir=config_dir)
                except Exception as e:
                    logger.error("Failed to create fringe map for %s: %s", filter, e)
                    raise
        else:
            logger.info("Skipping fringe map creation (to_make_fringe_map false)")

    # Make bad pixel map
    if proc_flags.get('to_make_bad_pixel_map', False):
        logger.info("Creating bad pixel map...")

        # Get preferred filter from config
        preferred_filter = config.get('bad_pixel_correction', {}).get('preferred_flat_filter', None)

        if preferred_filter is None:
            logger.error("No preferred_flat_filter specified in date configuration")
            raise ValueError("preferred_flat_filter must be specified in date configuration for BPM creation")

        logger.info("Using preferred flat filter: %s", preferred_filter)

        # Load required calibration frames
        bias_file = outdir / 'calib' / f"{inst_settings['run']}_master_bias.fits"
        dark_file = outdir / 'calib' / f"{inst_settings['run']}_master_dark.fits"
        flat_file = outdir / 'calib' / f"{inst_settings['run']}_master_flat_{preferred_filter}.fits"

        logger.debug("Loading calibration frames for BPM creation:")
        logger.debug("  Bias: %s", bias_file)
        logger.debug("  Dark: %s", dark_file)
        logger.debug("  Flat: %s", flat_file)

        try:
            def _read_optional(path, label):
                if not Path(path).exists():
                    logger.info("No master %s for the bad pixel map; continuing "
                                "without it", label)
                    return None
                with fits.open(path) as hdul:
                    return hdul[0].data

            master_bias = _read_optional(bias_file, "bias")
            master_dark = _read_optional(dark_file, "dark")
            with fits.open(flat_file) as hdul:
                master_flat = hdul[0].data

            # Create BPM with calibration frames
            bpm = make_bad_pixel_map(outdir, inst_settings['run'],
                                     master_bias, master_dark, master_flat,
                                     config, instrument=instrument)

            if bpm is not None:
                logger.info("Bad pixel map created successfully")
            else:
                logger.info("Bad pixel map creation skipped (no configuration)")
                bpm = None

        except Exception as e:
            logger.error(f"Failed to create bad pixel map: {e}")
            raise
    else:
        # Try to load existing BPM if it exists
        bpm_path = caldir / "bad_pixel_map.fits"
        if bpm_path.exists():
            logger.info("Loading existing bad pixel map...")
            with fits.open(bpm_path) as hdul:
                bpm = hdul[0].data.astype(bool)
            logger.info("Loaded existing bad pixel map")
        else:
            logger.info("No bad pixel map found")
            bpm = None

    # Process science images, centroiding, and photometry
    if (proc_flags['to_reduce_science_images'] or
            proc_flags['to_centroid'] or
            proc_flags['to_aperture_photometry']):

        try:
            all_targets = find_targets(caldir, inst_settings['run'])
            logger.info(f"Found targets in file system: {all_targets}")

            # Load targets configuration and resolve positions
            targets_config = None
            if proc_flags['to_centroid'] or proc_flags['to_aperture_photometry']:
                logger.info("Loading targets configuration...")
                config_dir = Path(config_path).parent
                targets_config = load_targets_config(config_dir)
                logger.info("Targets configuration loaded successfully")

                (targets_to_process, initial_positions, tracking_stars,
                 target_coords) = resolve_target_positions(
                    config, targets_config, all_targets, instrument)
                check_time_inputs(targets_to_process, targets_config,
                                  inst_settings['date'], instrument)
                logger.info("Target positions resolved successfully")
            else:
                # If not doing centroiding or photometry, process all targets
                targets_to_process = sorted(all_targets)
                initial_positions = None
                tracking_stars = None
                target_coords = [None] * len(targets_to_process)

            # Copy configuration files to log directory for record keeping
            copy_config_files(config_path, targets_config, targets_to_process, outdir, config)

            for i, target in enumerate(targets_to_process):
                logger.info(f"Processing target {i + 1}/{len(targets_to_process)}: {target}")

                # Check if we should use streaming processing
                use_streaming = (proc_flags['to_reduce_science_images'] and
                                 proc_flags['to_centroid'] and
                                 proc_flags['to_aperture_photometry'])

                if use_streaming:
                    logger.info(f"Using streaming processing for target {target}")

                    from quoits.streaming_processor import process_images_streaming
                    reducer = build_reducer(instrument, outdir,
                                            inst_settings['run'], target, bpm)

                    # Prepare parameters
                    initial_position = initial_positions[i]
                    tracking_star = tracking_stars[i]

                    centroid_params = {
                        'boxsize': centroid_settings['boxsize'],
                        'nlimit_centroid': centroid_settings['nlimit_centroid'],
                        'clip_centroid': centroid_settings['clip_centroid'],
                        'sky_sigma': centroid_settings['sky_sigma'],
                        'tracking_star': tracking_star,
                        'flux_above_value': centroid_settings['flux_above_value'],
                        'mask_centroid_pixels': centroid_settings['mask_centroid_pixels']
                    }

                    photometry_params = {
                        'aper_min': photometry_settings['aper_min'],
                        'aper_max': photometry_settings['aper_max'],
                        'SKYRAD_inner': photometry_settings['SKYRAD_inner'],
                        'SKYRAD_outer': photometry_settings['SKYRAD_outer'],
                        'sky_suppress': photometry_settings['sky_suppress'],
                        'exact': photometry_settings.get('exact_apertures', False)
                    }

                    try:
                        save_processed_images = config.get('save_processed_images_streaming', False)

                        successful_images, failed_images = process_images_streaming(
                            instrument, reducer, outdir, inst_settings['run'],
                            target, config, initial_position, centroid_params,
                            photometry_params, bad_pixel_map=bpm,
                            save_processed_images=save_processed_images,
                            target_coord=target_coords[i]
                        )
                        logger.info(f"Streaming processing completed for {target}: {successful_images} successful")
                        if failed_images:
                            logger.warning(f"Failed images for {target}: {failed_images}")
                    except Exception as e:
                        logger.error(f"Failed streaming processing for {target}: {e}")
                        raise

                else:
                    # Fall back to original processing for partial workflows
                    logger.info(f"Using traditional processing for target {target}")

                    # Reduce science frames
                    if proc_flags['to_reduce_science_images']:
                        logger.info(f"Performing reduction for target {target}")
                        try:
                            seq_reducer = build_reducer(
                                instrument, outdir, inst_settings['run'],
                                target, bpm)
                            _ = reduce_science_frames(
                                instrument, seq_reducer, outdir,
                                inst_settings['run'], target,
                                target_coord=target_coords[i])
                            logger.info(f"Science frame reduction completed for {target}")
                        except Exception as e:
                            logger.error(f"Failed to reduce science frames for {target}: {e}")
                            raise

                    # Centroiding
                    if proc_flags['to_centroid']:
                        proc_list = caldir / f"{inst_settings['run']}_proc_{target}.list"
                        if not proc_list.exists():
                            raise FileNotFoundError(
                                f"There are no calibrated images of {target} to "
                                f"find the stars in. They are not kept when all "
                                f"the stages run together. Leave "
                                f"to_reduce_science_images on, and use "
                                f"--skip-existing-bias, --skip-existing-dark and "
                                f"--skip-existing-flat to save time.")
                        logger.info(f"Performing centroiding for target {target}")
                        initial_position = initial_positions[i]
                        tracking_star = tracking_stars[i]
                        logger.debug(f"Centroiding parameters: boxsize={centroid_settings['boxsize']}, "
                                     f"tracking_star={tracking_star}, flux_threshold={centroid_settings['flux_above_value']}")
                        try:
                            from quoits.centroid import centroid
                            centroid(instrument, outdir, inst_settings['run'],
                                     target, initial_position,
                                     centroid_settings['boxsize'],
                                     centroid_settings['nlimit_centroid'],
                                     centroid_settings['clip_centroid'],
                                     centroid_settings['sky_sigma'],
                                     tracking_star,
                                     centroid_settings['flux_above_value'],
                                     mask_centroid_pixels=centroid_settings['mask_centroid_pixels'],
                                     bad_pixel_map=bpm,
                                     target_coord=target_coords[i])
                            logger.info(f"Centroiding completed for {target}")
                        except Exception as e:
                            logger.error(f"Failed to perform centroiding for {target}: {e}")
                            raise

                    # Aperture photometry
                    if proc_flags['to_aperture_photometry']:
                        logger.info(f"Performing aperture photometry for target {target}")
                        logger.debug(
                            f"Photometry parameters: apertures={photometry_settings['aper_min']}-{photometry_settings['aper_max']}, "
                            f"sky_annulus={photometry_settings['SKYRAD_inner']}-{photometry_settings['SKYRAD_outer']}")
                        try:
                            from quoits.photometry import photometry
                            photometry(outdir, inst_settings['run'], target,
                                       config,
                                       photometry_settings['aper_min'],
                                       photometry_settings['aper_max'],
                                       photometry_settings['SKYRAD_inner'],
                                       photometry_settings['SKYRAD_outer'],
                                       photometry_settings['sky_suppress'],
                                       median_filter_window=photometry_settings['median_filter_window'],
                                       bad_pixel_map=bpm,
                                       exact=photometry_settings.get('exact_apertures', False),
                                       load_image=calibrated_image_loader(
                                           instrument, outdir,
                                           inst_settings['run'], target, bpm))
                            logger.info(f"Aperture photometry completed for {target}")
                        except Exception as e:
                            logger.error(f"Failed to perform aperture photometry for {target}: {e}")
                            raise

                logger.info(f"Completed processing for target {target}")

        except Exception as e:
            logger.error(f"Failed during target processing: {e}")
            raise
    else:
        # Even if not processing targets, copy the date config for record keeping
        try:
            copy_config_files(config_path, None, [], outdir, config)
        except Exception as e:
            logger.warning(f"Failed to copy date config file: {e}")

    # Run post-processing analysis and plots independently
    if proc_flags.get('to_run_analysis', False):
        logger.info("Running post-processing analysis and plots...")

        try:
            all_targets = find_targets(caldir, inst_settings['run'])
            logger.info("Found targets for analysis: %s", all_targets)

            # Load targets config to resolve which targets to process
            config_dir = Path(config_path).parent
            targets_config = load_targets_config(config_dir)
            targets_to_process, _, _, _ = resolve_target_positions(
                config, targets_config, all_targets, instrument)

            for target in targets_to_process:
                logger.info("Running analysis for target %s", target)

                photometry_dir = outdir / target / "photometry"

                if not photometry_dir.exists():
                    logger.warning("No photometry directory found for target %s, skipping", target)
                    continue

                # Load existing aperture tables
                aperture_tables = {}
                aperture_files = sorted(photometry_dir.glob("photometry_aper*.fits"))

                if not aperture_files:
                    logger.warning("No photometry files found for target %s, skipping", target)
                    continue

                logger.info("Loading %d aperture tables for target %s", len(aperture_files), target)

                for aperture_file in aperture_files:
                    aper_name = aperture_file.stem.replace("photometry_", "")
                    try:
                        from astropy.table import Table
                        aperture_tables[aper_name] = Table.read(aperture_file, format='fits')
                        logger.debug("Loaded %s", aperture_file.name)
                    except Exception as e:
                        logger.error("Failed to load %s: %s", aperture_file.name, e)
                        continue

                if not aperture_tables:
                    logger.warning("No aperture tables successfully loaded for %s, skipping", target)
                    continue

                # Run analysis
                from quoits.photometry_analysis import run_complete_analysis
                run_complete_analysis(aperture_tables, config, outdir, target,
                                      photometry_settings['median_filter_window'])

                # Run plots
                from quoits.photometry import create_photometry_plots
                create_photometry_plots(outdir, target, aperture_tables,
                                        photometry_settings['median_filter_window'],
                                        photometry_settings.get('time_bin_size', 0.005))

                logger.info("Analysis completed for target %s", target)

        except Exception as e:
            logger.error("Failed during post-processing analysis: %s", e)
            raise

    logger.info("=" * 60)
    logger.info("Pipeline completed successfully!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()