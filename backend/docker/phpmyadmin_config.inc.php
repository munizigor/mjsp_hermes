<?php
declare(strict_types=1);

$cfg['blowfish_secret'] = getenv('PMA_BLOWFISH_SECRET') ?: 'hermes_pma_default_secret_32byte';

$i = 1;
$cfg['Servers'][$i]['host'] = getenv('MARIADB_HOST') ?: 'mariadb';
$cfg['Servers'][$i]['port'] = (string) (getenv('MARIADB_PORT') ?: '3306');
$cfg['Servers'][$i]['connect_type'] = 'tcp';
$cfg['Servers'][$i]['compress'] = false;
$cfg['Servers'][$i]['AllowNoPassword'] = false;

$autologin = strtolower((string) getenv('PMA_AUTOLOGIN'));
if (in_array($autologin, ['1', 'true', 'yes'], true)) {
    $cfg['Servers'][$i]['auth_type'] = 'config';
    $cfg['Servers'][$i]['user'] = getenv('MARIADB_USER') ?: 'hermes_user';
    $cfg['Servers'][$i]['password'] = getenv('MARIADB_PASSWORD') ?: '';
} else {
    $cfg['Servers'][$i]['auth_type'] = 'cookie';
}

if (!empty(getenv('PMA_ABSOLUTE_URI'))) {
    $cfg['PmaAbsoluteUri'] = getenv('PMA_ABSOLUTE_URI');
}

$cfg['UploadDir'] = '';
$cfg['SaveDir'] = '';
$cfg['TempDir'] = '/opt/phpmyadmin/tmp';
$cfg['ZeroConf'] = false;
$cfg['SendErrorReports'] = 'never';

