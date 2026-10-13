import numpy as np
import os
import sys
import ntpath
import time
from . import util, html
from subprocess import Popen, PIPE

if sys.version_info[0] == 2:
    VisdomExceptionBase = Exception
else:
    VisdomExceptionBase = ConnectionError


def save_images(webpage, visuals, image_path, aspect_ratio=1.0, width=256):
    """Save images to the disk.

    Parameters:
        webpage (the HTML class) -- the HTML webpage class that stores these imaegs (see html.py for more details)
        visuals (OrderedDict)    -- an ordered dictionary that stores (name, images (either tensor or numpy) ) pairs
        image_path (str)         -- the string is used to create image paths
        aspect_ratio (float)     -- the aspect ratio of saved images
        width (int)              -- the images will be resized to width x width

    This function will save images stored in 'visuals' to the HTML file specified by 'webpage'.
    """
    image_dir = webpage.get_image_dir()
    short_path = ntpath.basename(image_path[0])
    name = os.path.splitext(short_path)[0]

    webpage.add_header(name)
    ims, txts, links = [], [], []

    for label, im_data in visuals.items():
        im = util.tensor2im(im_data)
        image_name = '%s/%s.png' % (label, name)
        os.makedirs(os.path.join(image_dir, label), exist_ok=True)
        save_path = os.path.join(image_dir, image_name)
        util.save_image(im, save_path, aspect_ratio=aspect_ratio)
        ims.append(image_name)
        txts.append(label)
        links.append(image_name)
    webpage.add_images(ims, txts, links, width=width)


class Visualizer():
    """This class includes several functions that can display/save images and print/save logging information.

    It uses a Python library 'visdom' for display, and a Python library 'dominate' (wrapped in 'HTML') for creating HTML files with images.
    """

    def __init__(self, opt):
        """Initialize the Visualizer class

        Parameters:
            opt -- stores all the experiment flags; needs to be a subclass of BaseOptions
        Step 1: Cache the training/test options
        Step 2: connect to a visdom server
        Step 3: create an HTML object for saveing HTML filters
        Step 4: create a logging file to store training losses
        """
        self.opt = opt  # cache the option
        if opt.display_id is None:
            self.display_id = np.random.randint(100000) * 10  # just a random display id
        else:
            self.display_id = opt.display_id
        self.use_html = opt.isTrain and not opt.no_html
        self.win_size = opt.display_winsize
        self.name = opt.name
        self.port = opt.display_port
        self.saved = False
        if self.display_id > 0:  # connect to a visdom server given <display_port> and <display_server>
            import visdom
            self.plot_data = {}
            self.ncols = opt.display_ncols
            if "tensorboard_base_url" not in os.environ:
                self.vis = visdom.Visdom(server=opt.display_server, port=opt.display_port, env=opt.display_env)
            else:
                self.vis = visdom.Visdom(port=2004,
                                         base_url=os.environ['tensorboard_base_url'] + '/visdom')
            if not self.vis.check_connection():
                self.create_visdom_connections()

        if self.use_html:  # create an HTML object at <checkpoints_dir>/web/; images will be saved under <checkpoints_dir>/web/images/
            self.web_dir = os.path.join(opt.checkpoints_dir, opt.name, 'web')
            self.img_dir = os.path.join(self.web_dir, 'images')
            print('create web directory %s...' % self.web_dir)
            util.mkdirs([self.web_dir, self.img_dir])
        # create a logging file to store training losses
        self.log_name = os.path.join(opt.checkpoints_dir, opt.name, 'loss_log.txt')
        with open(self.log_name, "a") as log_file:
            now = time.strftime("%c")
            log_file.write('================ Training Loss (%s) ================\n' % now)
        self.validation_log_name = os.path.join(opt.checkpoints_dir, opt.name, 'validation_metrics.log')
        with open(self.validation_log_name, 'a') as log_file:
            log_file.write('================ Validation Metrics (%s) ================\n' % now)

    def reset(self):
        """Reset the self.saved status"""
        self.saved = False

    def create_visdom_connections(self):
        """If the program could not connect to Visdom server, this function will start a new server at port < self.port > """
        cmd = sys.executable + ' -m visdom.server -p %d &>/dev/null &' % self.port
        print('\n\nCould not connect to Visdom server. \n Trying to start a server....')
        print('Command: %s' % cmd)
        Popen(cmd, shell=True, stdout=PIPE, stderr=PIPE)

    def display_current_results(self, visuals, epoch, save_result):
        """Display current results on visdom; save current results to an HTML file.

        Parameters:
            visuals (OrderedDict) - - dictionary of images to display or save
            epoch (int) - - the current epoch
            save_result (bool) - - if save the current results to an HTML file
        """
        if self.display_id > 0:  # show images in the browser using visdom
            ncols = self.ncols
            if ncols > 0:        # show all the images in one visdom panel
                ncols = min(ncols, len(visuals))
                h, w = next(iter(visuals.values())).shape[:2]
                table_css = """<style>
                        table {border-collapse: separate; border-spacing: 4px; white-space: nowrap; text-align: center}
                        table td {width: % dpx; height: % dpx; padding: 4px; outline: 4px solid black}
                        </style>""" % (w, h)  # create a table css
                # create a table of images.
                title = self.name
                label_html = ''
                label_html_row = ''
                images = []
                idx = 0
                for label, image in visuals.items():
                    image_numpy = util.tensor2im(image)
                    label_html_row += '<td>%s</td>' % label
                    images.append(image_numpy.transpose([2, 0, 1]))
                    idx += 1
                    if idx % ncols == 0:
                        label_html += '<tr>%s</tr>' % label_html_row
                        label_html_row = ''
                white_image = np.ones_like(image_numpy.transpose([2, 0, 1])) * 255
                while idx % ncols != 0:
                    images.append(white_image)
                    label_html_row += '<td></td>'
                    idx += 1
                if label_html_row != '':
                    label_html += '<tr>%s</tr>' % label_html_row
                try:
                    self.vis.images(images, ncols, 2, self.display_id + 1,
                                    None, dict(title=title + ' images'))
                    label_html = '<table>%s</table>' % label_html
                    self.vis.text(table_css + label_html, win=self.display_id + 2,
                                  opts=dict(title=title + ' labels'))
                except VisdomExceptionBase:
                    self.create_visdom_connections()

            else:     # show each image in a separate visdom panel;
                idx = 1
                try:
                    for label, image in visuals.items():
                        image_numpy = util.tensor2im(image)
                        self.vis.image(
                            image_numpy.transpose([2, 0, 1]),
                            self.display_id + idx,
                            None,
                            dict(title=label)
                        )
                        idx += 1
                except VisdomExceptionBase:
                    self.create_visdom_connections()

        if self.use_html and (save_result or not self.saved):  # save images to an HTML file if they haven't been saved.
            self.saved = True
            # save images to the disk
            for label, image in visuals.items():
                image_numpy = util.tensor2im(image)
                img_path = os.path.join(self.img_dir, 'epoch%.3d_%s.png' % (epoch, label))
                util.save_image(image_numpy, img_path)

            # update website
            webpage = html.HTML(self.web_dir, 'Experiment name = %s' % self.name, refresh=0)
            for n in range(epoch, 0, -1):
                webpage.add_header('epoch [%d]' % n)
                ims, txts, links = [], [], []

                for label, image_numpy in visuals.items():
                    image_numpy = util.tensor2im(image)
                    img_path = 'epoch%.3d_%s.png' % (n, label)
                    ims.append(img_path)
                    txts.append(label)
                    links.append(img_path)
                webpage.add_images(ims, txts, links, width=self.win_size)
            webpage.save()

    def display_validation_timesteps(self, visuals, epoch, sample_name='', iters=None):
        """Display and save one validation sample's images in insertion order.

        visuals: ordered mapping such as source, step_1, ..., step_T, target.
            Values follow util.tensor2im: [1, C, H, W] tensors in [-1, 1],
            or HWC NumPy images in [0, 255]. All images must share a size.
        epoch, sample_name, iters: display labels; epoch/iters also identify saved
            PNG files. Images are saved on each call when self.use_html is enabled,
            including when Visdom is disabled. No inference or dataset access.
        Future caller: visualizer.display_validation_timesteps(
            val_visuals, epoch, sample_name, total_iters)
        """
        if not visuals or (self.display_id <= 0 and not self.use_html):
            return

        from html import escape

        converted = {label: util.tensor2im(image) for label, image in visuals.items()}
        if self.use_html:
            prefix = 'epoch%.3d' % epoch
            if iters is not None:
                prefix += '_iter%d' % iters
            for label, image in converted.items():
                img_path = os.path.join(self.img_dir, '%s_validation_%s.png' % (prefix, label))
                util.save_image(image, img_path)

        if self.display_id <= 0:
            return

        images = [image.transpose(2, 0, 1) for image in converted.values()]
        if any(image.shape != images[0].shape for image in images):
            raise ValueError('Validation timestep images must have matching sizes')
        ncols = min(self.ncols, len(images)) if self.ncols > 0 else len(images)
        labels = [escape(str(label)) for label in visuals]
        rows = []
        for start in range(0, len(labels), ncols):
            row = labels[start:start + ncols]
            row += [''] * (ncols - len(row))
            rows.append('<tr>' + ''.join('<td>%s</td>' % label for label in row) + '</tr>')
        title = '%s validation: %s (epoch %s)' % (self.name, sample_name, epoch)
        if iters is not None:
            title += ' (iters %s)' % iters
        # String window IDs keep validation separate from numeric training IDs.
        window = '%s_validation_timesteps' % self.display_id
        try:
            self.vis.images(np.stack(images), nrow=ncols, padding=2, win=window,
                            opts=dict(title=title))
            self.vis.text('<table style="text-align:center">%s</table>' % ''.join(rows),
                          win=window + '_labels', opts=dict(title=title + ' labels'))
        except VisdomExceptionBase:
            self.create_visdom_connections()

    def plot_validation_metrics(self, epoch, counter_ratio, metrics):
        """Plot supplied PSNR and SSIM in a separate window, like training losses.

        epoch/counter_ratio use the same x-axis convention as plot_current_losses.
        metrics is validate()'s result: {'PSNR': float, 'SSIM': float, ...}.
        num_images and other metadata are ignored. Both curves use their raw
        values on separate y axes (left: PSNR in dB, right: SSIM).
        Uses Visdom's plotlyplot interface (requires plotly); no metrics are computed.
        Future caller: visualizer.plot_validation_metrics(
            epoch, epoch_iter / dataset_size, metrics)
        """
        if self.display_id <= 0 or not metrics:
            return

        legend = ['PSNR', 'SSIM']
        values = [float(metrics[name]) for name in legend]
        if not hasattr(self, 'validation_plot_data'):
            self.validation_plot_data = {'X': [], 'Y': [], 'legend': legend}
        plot_data = self.validation_plot_data
        position = epoch + counter_ratio
        # Iter and epoch checkpoints can refer to the same model/update.
        if plot_data['X'] and plot_data['X'][-1] == position:
            plot_data['Y'][-1] = values
        else:
            plot_data['X'].append(position)
            plot_data['Y'].append(values)
        # Visdom cannot draw infinity (e.g. PSNR for identical images).
        # Keep the raw history and show nonfinite points as gaps, not fake scores.
        plotted_values = np.array(plot_data['Y'], dtype=float)
        plotted_values[~np.isfinite(plotted_values)] = np.nan
        colors = ['#1f77b4', '#ff7f0e']
        figure = {
            'data': [
                dict(type='scatter', mode='lines+markers', name=name,
                     x=list(plot_data['X']),
                     y=[float(value) if np.isfinite(value) else None
                        for value in plotted_values[:, index]],
                     yaxis='y' if index == 0 else 'y2',
                     line=dict(color=colors[index]), connectgaps=False)
                for index, name in enumerate(legend)
            ],
            'layout': dict(
                title=self.name + ' validation metrics',
                xaxis=dict(title='epoch'),
                yaxis=dict(title='PSNR (dB)', side='left', autorange=True,
                           tickfont=dict(color=colors[0])),
                yaxis2=dict(title='SSIM', side='right', overlaying='y',
                            autorange=True, showgrid=False,
                            tickfont=dict(color=colors[1])),
                legend=dict(orientation='h', x=0, y=1.15),
                margin=dict(l=70, r=70, t=80, b=50),
            ),
        }
        try:
            self.vis.plotlyplot(
                figure,
                win='%s_validation_metrics' % self.display_id)
        except VisdomExceptionBase:
            self.create_visdom_connections()

    def plot_current_losses(self, epoch, counter_ratio, losses):
        """display the current losses on visdom display: dictionary of error labels and values

        Parameters:
            epoch (int)           -- current epoch
            counter_ratio (float) -- progress (percentage) in the current epoch, between 0 to 1
            losses (OrderedDict)  -- training losses stored in the format of (name, float) pairs
        """
        if len(losses) == 0:
            return

        plot_name = '_'.join(list(losses.keys()))

        if plot_name not in self.plot_data:
            self.plot_data[plot_name] = {'X': [], 'Y': [], 'legend': list(losses.keys())}

        plot_data = self.plot_data[plot_name]
        plot_id = list(self.plot_data.keys()).index(plot_name)

        plot_data['X'].append(epoch + counter_ratio)
        plot_data['Y'].append([losses[k] for k in plot_data['legend']])
        try:
            self.vis.line(
                X=np.stack([np.array(plot_data['X'])] * len(plot_data['legend']), 1),
                Y=np.array(plot_data['Y']),
                opts={
                    'title': self.name,
                    'legend': plot_data['legend'],
                    'xlabel': 'epoch',
                    'ylabel': 'loss'},
                win=self.display_id - plot_id)
        except VisdomExceptionBase:
            self.create_visdom_connections()

    def print_validation_metrics(self, epoch, iters, metrics, checkpoint):
        """Print supplied validation metrics and append them to the experiment log.

        iters is the cumulative training sample count; checkpoint identifies the
        iter/epoch save that triggered validation. Works without Visdom or HTML.
        """
        message = ('Validation (epoch: %d, iters: %d, checkpoint: %s) '
                   'PSNR: %.4f SSIM: %.6f num_images: %d' %
                   (epoch, iters, checkpoint, metrics['PSNR'], metrics['SSIM'],
                    metrics['num_images']))
        print(message)
        with open(self.validation_log_name, 'a') as log_file:
            log_file.write('%s\n' % message)

    # losses: same format as |losses| of plot_current_losses
    def print_current_losses(self, epoch, iters, losses, t_comp, t_data):
        """print current losses on console; also save the losses to the disk

        Parameters:
            epoch (int) -- current epoch
            iters (int) -- current training iteration during this epoch (reset to 0 at the end of every epoch)
            losses (OrderedDict) -- training losses stored in the format of (name, float) pairs
            t_comp (float) -- computational time per data point (normalized by batch_size)
            t_data (float) -- data loading time per data point (normalized by batch_size)
        """
        message = '(epoch: %d, iters: %d, time: %.3f, data: %.3f) ' % (epoch, iters, t_comp, t_data)
        for k, v in losses.items():
            message += '%s: %.3f ' % (k, v)

        print(message)  # print the message
        with open(self.log_name, "a") as log_file:
            log_file.write('%s\n' % message)  # save the message
